"""Testy jednostkowe dla resilience.py w Alfons orchestrator."""
import os
import sys
import threading
import time
import unittest
from pathlib import Path

# Umożliwienie importu z katalogu nadrzędnego oraz hermes-agent
PLUGIN_DIR = str(Path(__file__).resolve().parent.parent)
for p in [PLUGIN_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from resilience import (
    CircuitBreaker,
    Reflection,
    ReflexionMemory,
    EscalationLevel,
    EscalationState,
    EscalationLadder,
    poka_yoke_error,
)


class TestCircuitBreaker(unittest.TestCase):
    """Testy dla CircuitBreaker."""

    def test_open_after_threshold(self):
        """Test otwarcia circuitu po osiągnięciu failure_threshold."""
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=10.0)
        self.assertFalse(cb.is_open("read_file"))
        self.assertEqual(cb.get_blocked_tools(), [])

        # 1st failure
        cb.record_failure("read_file", "error 1")
        self.assertFalse(cb.is_open("read_file"))
        self.assertEqual(cb.get_blocked_tools(), [])

        # 2nd failure -> threshold reached
        cb.record_failure("read_file", "error 2")
        self.assertTrue(cb.is_open("read_file"))
        self.assertIn("read_file", cb.get_blocked_tools())

    def test_auto_recovery_timeout(self):
        """Test automatycznego resetu (recovery) po upływie recovery_timeout."""
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=0.1)
        cb.record_failure("write_file", "disk full")
        self.assertTrue(cb.is_open("write_file"))

        # Czekamy na upłynięcie recovery_timeout
        time.sleep(0.15)
        self.assertFalse(cb.is_open("write_file"))
        self.assertNotIn("write_file", cb.get_blocked_tools())

    def test_reset_specific_and_all(self):
        """Test ręcznego resetowania pojedynczego narzędzia i wszystkich narzędzi."""
        cb = CircuitBreaker(failure_threshold=1, recovery_timeout=60.0)
        cb.record_failure("tool_a", "fail")
        cb.record_failure("tool_b", "fail")

        self.assertTrue(cb.is_open("tool_a"))
        self.assertTrue(cb.is_open("tool_b"))

        # Reset pojedynczego narzędzia
        cb.reset("tool_a")
        self.assertFalse(cb.is_open("tool_a"))
        self.assertTrue(cb.is_open("tool_b"))

        # Reset wszystkich narzędzi
        cb.reset()
        self.assertFalse(cb.is_open("tool_b"))
        self.assertEqual(cb.get_blocked_tools(), [])

    def test_record_success_resets_failures(self):
        """Test że sukces przed progiem resetuje licznik faili."""
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=60.0)
        cb.record_failure("terminal", "syntax error")
        self.assertFalse(cb.is_open("terminal"))

        # Sukces resetuje historię błędów dla tego narzędzia
        cb.record_success("terminal")

        # Kolejny błąd to znowu dopiero 1. failure
        cb.record_failure("terminal", "syntax error")
        self.assertFalse(cb.is_open("terminal"))

    def test_alternative_suggestions(self):
        """Test zwracania alternatyw dla znanych i nieznanych narzędzi."""
        cb = CircuitBreaker()
        read_alt = cb.get_alternative_suggestion("read_file")
        self.assertIn("list_directory", read_alt)

        term_alt = cb.get_alternative_suggestion("terminal")
        self.assertIn("PATH", term_alt)

        web_alt = cb.get_alternative_suggestion("web_search")
        self.assertIn("memory_read", web_alt)

        unknown_alt = cb.get_alternative_suggestion("custom_tool_xyz")
        self.assertIn("custom_tool_xyz", unknown_alt)

    def test_cleanup_old_failures(self):
        """Test czyszczenia failure timestamps starszych niż 2 * recovery_timeout."""
        cb = CircuitBreaker(failure_threshold=2, recovery_timeout=0.05)
        cb.record_failure("test_tool", "fail 1")
        # Czekamy dłużej niż 2 * recovery_timeout (0.1s)
        time.sleep(0.12)
        # Kolejny błąd po wyczyszczeniu starego — nie powinien otworzyć obwodu
        cb.record_failure("test_tool", "fail 2")
        self.assertFalse(cb.is_open("test_tool"))

    def test_thread_safety(self):
        """Test współbieżnego wywoływania CircuitBreaker z wielu wątków."""
        cb = CircuitBreaker(failure_threshold=5, recovery_timeout=10.0)
        threads = []

        def worker():
            for _ in range(10):
                cb.record_failure("tool_t")
                _ = cb.is_open("tool_t")

        for _ in range(5):
            t = threading.Thread(target=worker)
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        self.assertTrue(cb.is_open("tool_t"))


class TestReflexionMemory(unittest.TestCase):
    """Testy dla ReflexionMemory."""

    def test_add_reflection(self):
        """Test dodawania refleksji i poprawności pól."""
        mem = ReflexionMemory(max_reflections=5)
        ref = mem.add_reflection(
            turn_number=1,
            action_taken="read_file('config.json')",
            error_observed="FileNotFoundError",
            root_cause="Plik nie istnieje w bieżącym katalogu",
            corrective_action="Użyj list_directory aby znaleźć właściwy plik",
            tool_name="read_file",
        )
        self.assertIsInstance(ref, Reflection)
        self.assertEqual(ref.turn_number, 1)
        self.assertEqual(len(mem), 1)
        self.assertEqual(len(mem.get_reflections()), 1)

    def test_sliding_window_fifo(self):
        """Test sliding window FIFO przy przekroczeniu limitu max_reflections."""
        mem = ReflexionMemory(max_reflections=3)
        for i in range(1, 5):
            mem.add_reflection(
                turn_number=i,
                action_taken=f"action_{i}",
                error_observed=f"error_{i}",
                root_cause=f"cause_{i}",
                corrective_action=f"fix_{i}",
            )

        self.assertEqual(len(mem), 3)
        reflections = mem.get_reflections()
        # Najstarsza refleksja (turn_number=1) została usunięta
        self.assertEqual([r.turn_number for r in reflections], [2, 3, 4])

    def test_negative_constraints(self):
        """Test generowania negatywnych ograniczeń w wymaganym formacie."""
        mem = ReflexionMemory(max_reflections=3)
        mem.add_reflection(
            turn_number=1,
            action_taken="cat /etc/passwd",
            error_observed="PermissionDenied",
            root_cause="brak uprawnień roota",
            corrective_action="sprawdź pliki lokalne projektu",
        )

        constraints = mem.get_negative_constraints()
        self.assertEqual(len(constraints), 1)
        expected = "NIE rób cat /etc/passwd, bo brak uprawnień roota. ZAMIAST tego: sprawdź pliki lokalne projektu."
        self.assertEqual(constraints[0], expected)

    def test_context_block(self):
        """Test generowania bloku tekstu do kontekstu agenta."""
        mem = ReflexionMemory()
        self.assertEqual(mem.get_context_block(), "")

        mem.add_reflection(
            turn_number=1,
            action_taken="uruchomienie skryptu run.sh",
            error_observed="command not found",
            root_cause="brak skryptu w PATH",
            corrective_action="uruchom ./run.sh bezpośrednio",
        )

        block = mem.get_context_block()
        self.assertIn("=== REFLEKSJE Z POPRZEDNICH PRÓB ===", block)
        self.assertIn("[1] Próbowałem uruchomienie skryptu run.sh", block)
        self.assertIn("błąd command not found", block)
        self.assertIn("przyczyna: brak skryptu w PATH", block)
        self.assertIn("NASTĘPNYM RAZEM: uruchom ./run.sh bezpośrednio", block)
        self.assertTrue(block.endswith("==="))

    def test_has_similar_failure(self):
        """Test fuzzy match has_similar_failure (>50% słów wspólnych)."""
        mem = ReflexionMemory()
        mem.add_reflection(
            turn_number=1,
            action_taken="read file configuration from config json",
            error_observed="file not found on disk error",
            root_cause="plik w złej lokalizacji",
            corrective_action="sprawdź katalog",
        )

        # Dopasowanie po akcji (>50% słów)
        self.assertTrue(
            mem.has_similar_failure(
                action="read file configuration from config json again",
                error="different error completely",
            )
        )

        # Dopasowanie po błędzie (>50% słów)
        self.assertTrue(
            mem.has_similar_failure(
                action="completely new action",
                error="file not found on disk error occurred",
            )
        )

        # Zupełnie inny błąd i akcja
        self.assertFalse(
            mem.has_similar_failure(
                action="run pytest unit tests",
                error="assertion failure mismatch",
            )
        )

    def test_clear(self):
        """Test czyszczenia pamięci refleksji."""
        mem = ReflexionMemory()
        mem.add_reflection(1, "act", "err", "cause", "fix")
        self.assertEqual(len(mem), 1)
        mem.clear()
        self.assertEqual(len(mem), 0)
        self.assertEqual(mem.get_context_block(), "")

    def test_thread_safety(self):
        """Test wielowątkowego dodawania refleksji."""
        mem = ReflexionMemory(max_reflections=10)
        threads = []

        def worker(num):
            for i in range(10):
                mem.add_reflection(num * 10 + i, f"act_{num}", f"err_{num}", "cause", "fix")
                _ = mem.get_negative_constraints()

        for t_idx in range(5):
            t = threading.Thread(target=worker, args=(t_idx,))
            threads.append(t)
            t.start()

        for t in threads:
            t.join()

        self.assertEqual(len(mem), 10)


class TestEscalationLadder(unittest.TestCase):
    """Testy dla EscalationLadder."""

    def test_escalation_levels_1_to_2_to_3(self):
        """Test przejścia drabiny eskalacji przez poziomy 1 -> 2 -> 3."""
        ladder = EscalationLadder(max_attempts_per_level=2)
        self.assertEqual(ladder.get_current_level(), EscalationLevel.SELF_REPAIR)

        # Poziom 1, próba 1
        s1 = ladder.record_attempt(success=False)
        self.assertEqual(s1.current_level, EscalationLevel.SELF_REPAIR)
        self.assertEqual(s1.attempts_at_level, 1)
        self.assertTrue(s1.reflexion_applied)
        self.assertFalse(s1.circuit_breaker_applied)
        self.assertFalse(s1.should_metagat)

        # Poziom 1, próba 2 (wyczerpanie poziomu 1)
        s2 = ladder.record_attempt(success=False)
        self.assertEqual(s2.current_level, EscalationLevel.SELF_REPAIR)
        self.assertEqual(s2.attempts_at_level, 2)
        self.assertTrue(ladder.should_escalate())

        # Poziom 2, próba 1 (kolejna próba po wyczerpaniu poziomu 1 auto-eskaluje)
        s3 = ladder.record_attempt(success=False)
        self.assertEqual(s3.current_level, EscalationLevel.STRATEGY_PIVOT)
        self.assertEqual(s3.attempts_at_level, 1)
        self.assertTrue(s3.reflexion_applied)
        self.assertTrue(s3.circuit_breaker_applied)
        self.assertFalse(s3.should_metagat)

        # Poziom 2, próba 2 (wyczerpanie poziomu 2)
        s4 = ladder.record_attempt(success=False)
        self.assertEqual(s4.current_level, EscalationLevel.STRATEGY_PIVOT)
        self.assertEqual(s4.attempts_at_level, 2)
        self.assertTrue(ladder.should_escalate())

        # Poziom 3, próba 1 (auto-eskalacja do METAGAT)
        s5 = ladder.record_attempt(success=False)
        self.assertEqual(s5.current_level, EscalationLevel.METAGAT)
        self.assertEqual(s5.attempts_at_level, 1)
        self.assertTrue(s5.reflexion_applied)
        self.assertTrue(s5.circuit_breaker_applied)
        self.assertTrue(s5.should_metagat)
        self.assertFalse(ladder.should_escalate())  # Level 3 nie eskaluje wyżej

    def test_should_escalate(self):
        """Test warunku should_escalate na poszczególnych etapach."""
        ladder = EscalationLadder(max_attempts_per_level=2)
        self.assertFalse(ladder.should_escalate())

        ladder.record_attempt(success=False)
        self.assertFalse(ladder.should_escalate())

        ladder.record_attempt(success=False)
        self.assertTrue(ladder.should_escalate())

        # Ręczna eskalacja resetuje licznik na nowym poziomie
        ladder.escalate()
        self.assertEqual(ladder.get_current_level(), EscalationLevel.STRATEGY_PIVOT)
        self.assertFalse(ladder.should_escalate())

    def test_is_exhausted(self):
        """Test wykrywania wyczerpania wszystkich szczebli eskalacji."""
        ladder = EscalationLadder(max_attempts_per_level=2)

        # Próby na poziomie 1
        ladder.record_attempt(False)
        ladder.record_attempt(False)
        self.assertFalse(ladder.is_exhausted())

        # Próby na poziomie 2
        ladder.record_attempt(False)
        ladder.record_attempt(False)
        self.assertFalse(ladder.is_exhausted())

        # Próby na poziomie 3 (METAGAT)
        ladder.record_attempt(False)  # attempt 1 at METAGAT
        self.assertFalse(ladder.is_exhausted())

        ladder.record_attempt(False)  # attempt 2 at METAGAT -> wyczerpane!
        self.assertTrue(ladder.is_exhausted())

    def test_intervention_prompts(self):
        """Test poprawności promptów interwencyjnych dla każdego poziomu."""
        ladder = EscalationLadder(max_attempts_per_level=1)

        p1 = ladder.get_intervention_prompt()
        self.assertIn("Dlaczego zawiodło? Napisz refleksję i spróbuj INACZEJ.", p1)

        ladder.escalate()
        p2 = ladder.get_intervention_prompt()
        self.assertIn("Narzędzie/podejście zawiodło wielokrotnie. Użyj ALTERNATYWNEGO narzędzia lub strategii.", p2)

        ladder.escalate()
        p3 = ladder.get_intervention_prompt()
        self.assertIn("Wszystkie strategie zawiodły. Zredukuj zakres do minimalnego podzbioru.", p3)

    def test_success_resets_attempts_at_level(self):
        """Test że sukces resetuje licznik prób na bieżącym poziomie."""
        ladder = EscalationLadder(max_attempts_per_level=2)
        ladder.record_attempt(False)
        self.assertEqual(ladder.get_state().attempts_at_level, 1)

        ladder.record_attempt(True)
        self.assertEqual(ladder.get_state().attempts_at_level, 0)
        self.assertEqual(ladder.get_current_level(), EscalationLevel.SELF_REPAIR)

    def test_reset(self):
        """Test resetowania drabiny do stanu początkowego."""
        ladder = EscalationLadder(max_attempts_per_level=1)
        ladder.record_attempt(False)
        ladder.escalate()
        self.assertEqual(ladder.get_current_level(), EscalationLevel.STRATEGY_PIVOT)

        ladder.reset()
        self.assertEqual(ladder.get_current_level(), EscalationLevel.SELF_REPAIR)
        self.assertEqual(ladder.get_state().attempts_at_level, 0)
        self.assertEqual(ladder.get_state().total_attempts, 0)
        self.assertFalse(ladder.is_exhausted())


class TestPokaYokeError(unittest.TestCase):
    """Testy dla funkcji poka_yoke_error."""

    def test_file_not_found_with_available_files(self):
        """Test FileNotFoundError z dostępnymi plikami w kontekście."""
        raw_error = "FileNotFoundError: config.json"
        ctx = {"available_files": ["config.yaml", "settings.py"]}
        msg = poka_yoke_error("read_file", raw_error, ctx)

        expected = "Plik 'config.json' nie istnieje. Dostępne pliki w katalogu: ['config.yaml', 'settings.py']. Spróbuj jednego z nich."
        self.assertEqual(msg, expected)

    def test_file_not_found_with_similar_names(self):
        """Test FileNotFoundError z podobnymi nazwami w kontekście."""
        raw_error = "No such file or directory: 'settings.ini'"
        ctx = {"similar_names": ["settings.yaml"]}
        msg = poka_yoke_error("read_file", raw_error, ctx)

        self.assertIn("Plik 'settings.ini' nie istnieje.", msg)
        self.assertIn("Podobne nazwy: ['settings.yaml'].", msg)
        self.assertIn("Spróbuj jednego z nich.", msg)

    def test_file_not_found_no_context(self):
        """Test FileNotFoundError bez dodatkowego kontekstu."""
        raw_error = "FileNotFoundError: missing.txt"
        msg = poka_yoke_error("read_file", raw_error)
        self.assertIn("Plik 'missing.txt' nie istnieje.", msg)
        self.assertIn("Sprawdź ścieżkę lub wylistuj katalog.", msg)

    def test_permission_error(self):
        """Test komunikatu dla PermissionError."""
        raw_error = "PermissionError: [Errno 13] Access denied: '/root/secret'"
        msg = poka_yoke_error("write_file", raw_error)
        self.assertIn("Brak uprawnień dostępu dla narzędzia 'write_file'", msg)
        self.assertIn("sudo/chmod", msg)

    def test_connection_and_timeout_error(self):
        """Test komunikatu dla błędów połączenia i timeoutu."""
        raw_error = "ConnectionError: Request timeout after 30s"
        msg = poka_yoke_error("web_search", raw_error)
        self.assertIn("Błąd połączenia lub przekroczenie limitu czasu dla narzędzia 'web_search'", msg)
        self.assertIn("retry", msg)

    def test_json_and_syntax_error(self):
        """Test komunikatu dla JSONDecodeError i SyntaxError."""
        raw_error = "json.decoder.JSONDecodeError: Expecting value: line 1 column 1"
        msg = poka_yoke_error("read_file", raw_error)
        self.assertIn("Błąd składni lub parsowania danych dla narzędzia 'read_file'", msg)
        self.assertIn("walidacji pliku", msg)

    def test_general_default_error(self):
        """Test domyślnego formatu komunikatu dla nieznanego błędu."""
        raw_error = "ValueError: unexpected parameter value 'xyz'"
        msg = poka_yoke_error("custom_calc", raw_error)
        expected = "Błąd narzędzia 'custom_calc': ValueError: unexpected parameter value 'xyz'. Spróbuj innego podejścia."
        self.assertEqual(msg, expected)


if __name__ == "__main__":
    unittest.main()
