import pytest

from steamshowcase.motor import proyecto


@pytest.fixture(autouse=True)
def carpetas_de_prueba(tmp_path, monkeypatch):
    """Las pruebas no deben escribir en las carpetas reales del programa."""
    monkeypatch.setattr(proyecto, "CARPETA_ZONAS", tmp_path / "_zonas")
    monkeypatch.setattr(proyecto, "CARPETA_PREAJUSTES", tmp_path / "_preajustes")
