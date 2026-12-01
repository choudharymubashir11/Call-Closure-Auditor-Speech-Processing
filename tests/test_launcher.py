from types import SimpleNamespace
import launcher as project
from pathlib import Path


def test_launcher_root_is_project_directory():
    assert project.ROOT==Path(project.__file__).resolve().parent


def test_setup_always_preserves_shared_libraries(monkeypatch,tmp_path):
    commands=[]
    monkeypatch.setattr(project,"ROOT",tmp_path)
    monkeypatch.setattr(project,"PYTHON",tmp_path/".venv/Scripts/python.exe")
    monkeypatch.setattr(project.subprocess,"run",lambda cmd,**kw: commands.append(cmd))
    project.repair_environment()
    assert "--system-site-packages" in commands[0]
    assert "--clear" not in commands[0]


def test_existing_environment_is_repaired_without_recreating_it(monkeypatch,tmp_path):
    exe=tmp_path/".venv/Scripts/python.exe";exe.parent.mkdir(parents=True);exe.touch()
    cfg=tmp_path/".venv/pyvenv.cfg";cfg.write_text("home = C:\\Python313\ninclude-system-site-packages = false\n")
    monkeypatch.setattr(project,"ROOT",tmp_path)
    monkeypatch.setattr(project,"PYTHON",exe)
    commands=[]
    monkeypatch.setattr(project.subprocess,"run",lambda cmd,**kw:commands.append(cmd))
    project.repair_environment();project.repair_environment()
    assert "include-system-site-packages = true" in cfg.read_text()
    assert commands==[]


def test_repeated_healthy_setup_does_not_reinstall(monkeypatch):
    commands=[]
    monkeypatch.setattr(project,"repair_environment",lambda:None)
    monkeypatch.setattr(project,"dependency_errors",lambda:[])
    monkeypatch.setattr(project.subprocess,"run",lambda cmd,**kw:commands.append(cmd))
    project.setup();project.setup()
    assert commands==[]


def test_browser_only_opens_after_health_and_uses_chosen_port(monkeypatch,tmp_path):
    events=[]
    monkeypatch.setattr(project,"ROOT",tmp_path)
    monkeypatch.setattr(project,"repair_environment",lambda:None)
    monkeypatch.setattr(project,"dependency_errors",lambda:[])
    monkeypatch.setattr(project,"choose_port",lambda:8507)
    monkeypatch.setattr(project,"health",lambda url:events.append(("health",url)) or True)
    monkeypatch.setattr(project.webbrowser,"open",lambda url,**kw:events.append(("browser",url)) or True)
    class Server:
        pid=123
        done=False
        def poll(self):return 0 if self.done else None
        def wait(self,**kw):self.done=True;return 0
    monkeypatch.setattr(project.subprocess,"Popen",lambda *a,**kw:Server())
    project.run()
    assert events==[("health","http://127.0.0.1:8507"),("browser","http://127.0.0.1:8507")]


def test_launcher_error_reports_missing_dependency(monkeypatch):
    monkeypatch.setattr(project,"repair_environment",lambda:None)
    monkeypatch.setattr(project,"dependency_errors",lambda:["numpy: not installed"])
    import pytest
    with pytest.raises(RuntimeError,match="Setup_Project.bat"):
        project.run(no_browser=True)
