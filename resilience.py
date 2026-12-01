"""Resilience and self-correction components for Alfons orchestrator.

Implements:
- CircuitBreaker: blocks failing tools and suggests alternatives.
- ReflexionMemory: stores reflections after errors (Reflexion pattern, NeurIPS 2023).
- EscalationLadder: 3-tier escalation ladder (SELF_REPAIR -> STRATEGY_PIVOT -> METAGAT).
- poka_yoke_error: transforms raw errors into actionable messages with suggestions.
"""
from __future__ import annotations

import re
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Set

__all__ = [
    "CircuitBreaker",
    "Reflection",
    "ReflexionMemory",
    "EscalationLevel",
    "EscalationState",
    "EscalationLadder",
    "poka_yoke_error",
]

_TOOL_ALTERNATIVES: Dict[str, str] = {
    "read_file": "Spróbuj: list_directory aby sprawdzić czy plik istnieje, lub web_search jeśli szukasz dokumentacji",
    "write_file": "Spróbuj: zapisz do innej ścieżki, lub użyj patch/sed zamiast pełnego write",
    "terminal": "Spróbuj: inną komendę lub sprawdź uprawnienia/PATH",
    "web_search": "Spróbuj: memory_read dla lokalnej wiedzy, lub zmień zapytanie",
    "browser": "Spróbuj: web_search dla informacji, lub terminal z curl",
}


class CircuitBreaker:
    """Blokuje narzędzie które failuje wielokrotnie."""

    def __init__(self, failure_threshold: int = 2, recovery_timeout: float = 30.0) -> None:
        """
        failure_threshold: ile razy narzędzie musi sfailować zanim circuit się otworzy
        recovery_timeout: sekundy do automatycznego resetu
        """
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
        self._failures: Dict[str, List[float]] = {}
        self._opened_at: Dict[str, float] = {}
        self._lock = threading.RLock()

    def _cleanup_old_failures(self, tool_name: str, now: float) -> None:
        """Usuwa timestamps starsze niż 2 * recovery_timeout."""
        max_age = 2 * self.recovery_timeout
        if tool_name in self._failures:
            self._failures[tool_name] = [t for t in self._failures[tool_name] if (now - t) <= max_age]
            if not self._failures[tool_name]:
                del self._failures[tool_name]

    def record_failure(self, tool_name: str, error_msg: str = "") -> None:
        """Rejestruje failure dla narzędzia."""
        now = time.time()
        with self._lock:
            self._cleanup_old_failures(tool_name, now)
            if tool_name not in self._failures:
                self._failures[tool_name] = []
            self._failures[tool_name].append(now)

            if len(self._failures[tool_name]) >= self.failure_threshold:
                if tool_name not in self._opened_at:
                    self._opened_at[tool_name] = now

    def record_success(self, tool_name: str) -> None:
        """Rejestruje sukces — resetuje licznik i zamyka circuit."""
        with self._lock:
            self._failures.pop(tool_name, None)
            self._opened_at.pop(tool_name, None)

    def is_open(self, tool_name: str) -> bool:
        """True jeśli circuit jest otwarty (narzędzie zablokowane)."""
        now = time.time()
        with self._lock:
            if tool_name in self._opened_at:
                opened_time = self._opened_at[tool_name]
                if (now - opened_time) >= self.recovery_timeout:
                    # Automatyczny recovery po upływie recovery_timeout
                    self._opened_at.pop(tool_name, None)
                    self._failures.pop(tool_name, None)
                    return False
                return True
            return False

    def get_blocked_tools(self) -> List[str]:
        """Lista aktualnie zablokowanych narzędzi."""
        with self._lock:
            blocked = []
            for tool in list(self._opened_at.keys()):
                if self.is_open(tool):
                    blocked.append(tool)
            return sorted(blocked)

    def get_alternative_suggestion(self, tool_name: str) -> str:
        """Zwraca sugestię alternatywnego podejścia."""
        with self._lock:
            if tool_name in _TOOL_ALTERNATIVES:
                return _TOOL_ALTERNATIVES[tool_name]
            return f"Narzędzie '{tool_name}' jest zablokowane. Spróbuj innego narzędzia lub zmień parametry wywołania."

    def reset(self, tool_name: Optional[str] = None) -> None:
        """Resetuje circuit(y). None = resetuj wszystkie."""
        with self._lock:
            if tool_name is None:
                self._failures.clear()
                self._opened_at.clear()
            else:
                self._failures.pop(tool_name, None)
                self._opened_at.pop(tool_name, None)


@dataclass
class Reflection:
    turn_number: int
    action_taken: str       # co agent próbował
    error_observed: str     # jaki błąd
    root_cause: str         # dlaczego zawiodło (analiza agenta)
    corrective_action: str  # co zrobić inaczej
    timestamp: float
    tool_name: str = ""


class ReflexionMemory:
    """Przechowuje refleksje agenta po błędach (wzorzec Reflexion z NeurIPS 2023)."""

    def __init__(self, max_reflections: int = 5) -> None:
        """max_reflections: ile refleksji trzymać (sliding window, FIFO)."""
        self.max_reflections = max_reflections
        self._reflections: List[Reflection] = []
        self._lock = threading.RLock()

    def add_reflection(
        self,
        turn_number: int,
        action_taken: str,
        error_observed: str,
        root_cause: str,
        corrective_action: str,
        tool_name: str = "",
        timestamp: Optional[float] = None,
    ) -> Reflection:
        """Dodaje refleksję. Jeśli przekroczono limit → usuwa najstarszą."""
        if timestamp is None:
            timestamp = time.time()
        ref = Reflection(
            turn_number=turn_number,
            action_taken=action_taken,
            error_observed=error_observed,
            root_cause=root_cause,
            corrective_action=corrective_action,
            timestamp=timestamp,
            tool_name=tool_name,
        )
        with self._lock:
            self._reflections.append(ref)
            while len(self._reflections) > self.max_reflections:
                self._reflections.pop(0)
        return ref

    def get_reflections(self) -> List[Reflection]:
        """Zwraca kopię listy refleksji."""
        with self._lock:
            return list(self._reflections)

    def get_negative_constraints(self) -> List[str]:
        """Zwraca listę negatywnych ograniczeń do wstrzyknięcia w prompt.
        Format: 'NIE rób X, bo Y. ZAMIAST tego: Z.'
        """
        with self._lock:
            constraints: List[str] = []
            for r in self._reflections:
                action = r.action_taken.strip().rstrip(".")
                cause = (r.root_cause.strip() or r.error_observed.strip()).rstrip(".")
                corrective = r.corrective_action.strip().rstrip(".")
                constraints.append(f"NIE rób {action}, bo {cause}. ZAMIAST tego: {corrective}.")
            return constraints

    def get_context_block(self) -> str:
        """Generuje blok tekstu do wstawienia w kontekst agenta.
        Np:
        === REFLEKSJE Z POPRZEDNICH PRÓB ===
        [1] Próbowałem X → błąd Y → przyczyna: Z → NASTĘPNYM RAZEM: W
        ===
        """
        with self._lock:
            if not self._reflections:
                return ""
            lines = ["=== REFLEKSJE Z POPRZEDNICH PRÓB ==="]
            for idx, r in enumerate(self._reflections, 1):
                action = r.action_taken.strip().rstrip(".")
                err = r.error_observed.strip().rstrip(".")
                cause = r.root_cause.strip().rstrip(".")
                corr = r.corrective_action.strip().rstrip(".")
                lines.append(
                    f"[{idx}] Próbowałem {action} → błąd {err} → przyczyna: {cause} → NASTĘPNYM RAZEM: {corr}"
                )
            lines.append("===")
            return "\n".join(lines)

    def has_similar_failure(self, action: str, error: str) -> bool:
        """Sprawdza czy podobny błąd już wystąpił (fuzzy match na action+error).

        Zasada:
        - Porównanie po lowercase
        - Jeśli action lub error zawiera >50% słów z istniejącej refleksji → True
        """
        def _extract_words(text: str) -> Set[str]:
            return set(re.findall(r"\w+", text.lower()))

        q_action_words = _extract_words(action)
        q_error_words = _extract_words(error)

        with self._lock:
            for r in self._reflections:
                r_action_words = _extract_words(r.action_taken)
                if r_action_words and q_action_words:
                    intersection = r_action_words & q_action_words
                    if (len(intersection) / len(r_action_words) > 0.5) or (
                        len(intersection) / len(q_action_words) > 0.5
                    ):
                        return True

                r_error_words = _extract_words(r.error_observed)
                if r_error_words and q_error_words:
                    intersection = r_error_words & q_error_words
                    if (len(intersection) / len(r_error_words) > 0.5) or (
                        len(intersection) / len(q_error_words) > 0.5
                    ):
                        return True
            return False

    def clear(self) -> None:
        """Czyści wszystkie refleksje."""
        with self._lock:
            self._reflections.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._reflections)


class EscalationLevel(Enum):
    SELF_REPAIR = 1     # Reflexion + retry
    STRATEGY_PIVOT = 2  # Circuit breaker + alternative approach
    METAGAT = 3         # Redukcja zakresu (istniejący mechanizm)


@dataclass
class EscalationState:
    current_level: EscalationLevel
    attempts_at_level: int
    max_attempts_per_level: int
    total_attempts: int
    reflexion_applied: bool
    circuit_breaker_applied: bool
    should_metagat: bool  # True dopiero na level 3


class EscalationLadder:
    """Drabina eskalacji — 3 szczeble przed poddaniem się."""

    def __init__(self, max_attempts_per_level: int = 2) -> None:
        """max_attempts_per_level: ile prób na każdym szczeblu."""
        self.max_attempts_per_level = max_attempts_per_level
        self.current_level = EscalationLevel.SELF_REPAIR
        self.attempts_at_level = 0
        self.total_attempts = 0
        self._lock = threading.RLock()

    def _get_state_unlocked(self) -> EscalationState:
        return EscalationState(
            current_level=self.current_level,
            attempts_at_level=self.attempts_at_level,
            max_attempts_per_level=self.max_attempts_per_level,
            total_attempts=self.total_attempts,
            reflexion_applied=self.current_level.value >= EscalationLevel.SELF_REPAIR.value,
            circuit_breaker_applied=self.current_level.value >= EscalationLevel.STRATEGY_PIVOT.value,
            should_metagat=self.current_level == EscalationLevel.METAGAT,
        )

    def get_state(self) -> EscalationState:
        """Zwraca aktualny stan eskalacji."""
        with self._lock:
            return self._get_state_unlocked()

    def get_current_level(self) -> EscalationLevel:
        """Aktualny szczebel."""
        with self._lock:
            return self.current_level

    def should_escalate(self) -> bool:
        """Czy należy przejść na wyższy szczebel."""
        with self._lock:
            return (
                self.attempts_at_level >= self.max_attempts_per_level
                and self.current_level != EscalationLevel.METAGAT
            )

    def is_exhausted(self) -> bool:
        """True jeśli wyczerpano WSZYSTKIE szczeble."""
        with self._lock:
            return (
                self.current_level == EscalationLevel.METAGAT
                and self.attempts_at_level >= self.max_attempts_per_level
            )

    def escalate(self) -> EscalationLevel:
        """Przechodzi na wyższy szczebel eskalacji."""
        with self._lock:
            if self.current_level == EscalationLevel.SELF_REPAIR:
                self.current_level = EscalationLevel.STRATEGY_PIVOT
                self.attempts_at_level = 0
            elif self.current_level == EscalationLevel.STRATEGY_PIVOT:
                self.current_level = EscalationLevel.METAGAT
                self.attempts_at_level = 0
            return self.current_level

    def record_attempt(self, success: bool) -> EscalationState:
        """Rejestruje próbę. Zwraca aktualny stan eskalacji."""
        with self._lock:
            if not success and self.should_escalate():
                self.escalate()

            self.total_attempts += 1
            if success:
                self.attempts_at_level = 0
            else:
                self.attempts_at_level += 1

            return self._get_state_unlocked()

    def get_intervention_prompt(self) -> str:
        """Zwraca prompt interwencyjny dla aktualnego szczebla.
        Level 1: 'Dlaczego zawiodło? Napisz refleksję i spróbuj INACZEJ.'
        Level 2: 'Narzędzie/podejście zawiodło wielokrotnie. Użyj ALTERNATYWNEGO narzędzia lub strategii.'
        Level 3: 'Wszystkie strategie zawiodły. Zredukuj zakres do minimalnego podzbioru.'
        """
        with self._lock:
            if self.current_level == EscalationLevel.SELF_REPAIR:
                return "Dlaczego zawiodło? Napisz refleksję i spróbuj INACZEJ."
            elif self.current_level == EscalationLevel.STRATEGY_PIVOT:
                return "Narzędzie/podejście zawiodło wielokrotnie. Użyj ALTERNATYWNEGO narzędzia lub strategii."
            elif self.current_level == EscalationLevel.METAGAT:
                return "Wszystkie strategie zawiodły. Zredukuj zakres do minimalnego podzbioru."
            return ""

    def reset(self) -> None:
        """Resetuje drabinę do poziomu 1."""
        with self._lock:
            self.current_level = EscalationLevel.SELF_REPAIR
            self.attempts_at_level = 0
            self.total_attempts = 0


def poka_yoke_error(tool_name: str, error_msg: str, available_context: Optional[Dict[str, Any]] = None) -> str:
    """Przekształca surowy błąd w pomocny komunikat z sugestiami.

    Zamiast: "FileNotFoundError: config.json"
    Daje: "Plik 'config.json' nie istnieje. Dostępne pliki w katalogu: ['config.yaml', 'settings.py']. Spróbuj jednego z nich."

    available_context może zawierać:
    - 'available_files': list[str] — pliki w katalogu
    - 'similar_names': list[str] — podobne nazwy
    - 'working_dir': str — aktualny katalog
    """
    ctx = available_context or {}
    err_lower = error_msg.lower()

    # 1. FileNotFoundError / No such file
    if "filenotfounderror" in err_lower or "no such file" in err_lower:
        filename: Optional[str] = None
        match_quote = re.search(r"['\"]([^'\"]+)['\"]", error_msg)
        if match_quote:
            filename = match_quote.group(1).strip()
        else:
            match_colon = re.search(
                r"(?:filenotfounderror|no such file(?: or directory)?):\s*(.*)",
                error_msg,
                re.IGNORECASE,
            )
            if match_colon:
                candidate = match_colon.group(1).strip()
                candidate = re.sub(r"^\[errno\s*\d+\]\s*", "", candidate, flags=re.IGNORECASE).strip()
                if candidate:
                    filename = candidate

        file_prefix = f"Plik '{filename}' nie istnieje." if filename else "Wskazany plik nie istnieje."

        available_files = ctx.get("available_files")
        similar_names = ctx.get("similar_names")
        working_dir = ctx.get("working_dir")

        suggestions: List[str] = []
        if available_files:
            suggestions.append(f"Dostępne pliki w katalogu: {available_files}.")
        if similar_names:
            suggestions.append(f"Podobne nazwy: {similar_names}.")
        if working_dir and not available_files and not similar_names:
            suggestions.append(f"Sprawdź ścieżkę w katalogu roboczym: {working_dir}.")

        if suggestions:
            return f"{file_prefix} {' '.join(suggestions)} Spróbuj jednego z nich."
        else:
            return f"{file_prefix} Sprawdź ścieżkę lub wylistuj katalog."

    # 2. PermissionError / Access denied
    if "permissionerror" in err_lower or "access denied" in err_lower or "permission denied" in err_lower:
        return (
            f"Brak uprawnień dostępu dla narzędzia '{tool_name}': {error_msg}. "
            "Spróbuj sudo/chmod, uruchom z wyższymi uprawnieniami lub użyj innej ścieżki."
        )

    # 3. ConnectionError / timeout
    if (
        "connectionerror" in err_lower
        or "timeout" in err_lower
        or "timed out" in err_lower
        or "connection refused" in err_lower
    ):
        return (
            f"Błąd połączenia lub przekroczenie limitu czasu dla narzędzia '{tool_name}': {error_msg}. "
            "Spróbuj ponowić próbę (retry) lub użyj innego endpointu."
        )

    # 4. JSONDecodeError / SyntaxError
    if "jsondecodeerror" in err_lower or "syntaxerror" in err_lower:
        return (
            f"Błąd składni lub parsowania danych dla narzędzia '{tool_name}': {error_msg}. "
            "Dokonaj walidacji pliku lub formatu danych przed ponownym użyciem."
        )

    # 5. Domyślnie
    return f"Błąd narzędzia '{tool_name}': {error_msg}. Spróbuj innego podejścia."
