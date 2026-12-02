import pytest

from cmapss import memory


def test_reconnait_le_manque_de_memoire():
    assert memory.lacks_memory(MemoryError())
    assert memory.lacks_memory(RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"))
    assert memory.lacks_memory(RuntimeError("bad allocation"))
    assert not memory.lacks_memory(ValueError("colonne inconnue"))


def test_attend_que_la_memoire_revienne(monkeypatch):
    free = iter([1.0, 2.0, 9.0])
    monkeypatch.setattr(memory, "ram", lambda: (next(free), 1.0))
    monkeypatch.setattr(memory, "gpu_free", lambda: 7.0)
    slept, said = [], []
    assert memory.wait(every=60, log=said.append, sleep=slept.append) == 120
    assert slept == [60, 60] and len(said) == 2


def test_s_arrete_si_ce_processus_est_le_probleme(monkeypatch):
    monkeypatch.setattr(memory, "ram", lambda: (1.0, memory.MAX_OWN + 1))
    monkeypatch.setattr(memory, "gpu_free", lambda: 7.0)
    with pytest.raises(SystemExit):
        memory.wait(sleep=lambda s: None)


def test_retente_seulement_les_manques_de_memoire(monkeypatch):
    monkeypatch.setattr(memory, "wait", lambda **k: 0)
    calls = []

    def job():
        calls.append(1)
        if len(calls) < 3:
            raise RuntimeError("CUDA out of memory")
        return "fait"

    assert memory.patiently(job, pause=1, log=lambda s: None, sleep=lambda s: None) == ("fait", 3)

    def bug():
        calls.append(1)
        raise ValueError("autre erreur")

    calls.clear()
    with pytest.raises(ValueError):
        memory.patiently(bug, sleep=lambda s: None)
    assert len(calls) == 1
