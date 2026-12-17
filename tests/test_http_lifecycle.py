"""Supervisor-facing process lifecycle: the adapter is the process the gateway
watches. A native engine crash must propagate as a nonzero exit (so crash
auto-restart fires), and stopping the adapter must take its engine process
group (engine + backend workers) with it."""
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

PLUGIN = Path(__file__).resolve().parents[1]
ADAPTER = PLUGIN / 'llm-asm-http.py'


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


@unittest.skipUnless(os.name == 'posix', 'adapter process supervision relies on POSIX process groups')
class ProcessLifecycleTests(unittest.TestCase):
    def env(self):
        return {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}

    def adapter_command(self, native_command):
        return [sys.executable, '-B', str(ADAPTER),
                '--host', '127.0.0.1', '--port', str(free_port()),
                '--upstream-port', str(free_port()),
                '--tool-format', 'none', '--', *native_command]

    def test_native_engine_failure_code_propagates_to_the_supervisor(self):
        command = self.adapter_command([
            sys.executable, '-c',
            'import sys, time; time.sleep(0.2); sys.exit(7)',
        ])
        result = subprocess.run(command, capture_output=True, text=True, timeout=20, env=self.env())
        self.assertEqual(result.returncode, 7, result.stderr)

    def test_sigterm_stops_the_engine_and_its_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            marker = str(Path(tmp) / 'pids.txt')
            child_code = (
                'import os, subprocess, sys, time\n'
                'worker = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])\n'
                'with open(sys.argv[1], "w") as handle:\n'
                '    handle.write("%d %d" % (os.getpid(), worker.pid))\n'
                'time.sleep(60)\n'
            )
            command = self.adapter_command([sys.executable, '-c', child_code, marker])
            adapter = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                       text=True, env=self.env())
            try:
                deadline = time.monotonic() + 15
                while not Path(marker).exists() and time.monotonic() < deadline:
                    if adapter.poll() is not None:
                        break
                    time.sleep(0.05)
                self.assertTrue(Path(marker).exists(), adapter.stderr.read() if adapter.poll() is not None else 'engine never started')
                engine_pid, worker_pid = (int(value) for value in Path(marker).read_text().split())
                self.assertTrue(pid_alive(engine_pid))
                self.assertTrue(pid_alive(worker_pid))

                adapter.send_signal(signal.SIGTERM)
                self.assertEqual(adapter.wait(timeout=20), 0)

                deadline = time.monotonic() + 5
                while time.monotonic() < deadline and (pid_alive(engine_pid) or pid_alive(worker_pid)):
                    time.sleep(0.05)
                self.assertFalse(pid_alive(engine_pid), 'engine process survived the adapter stop')
                self.assertFalse(pid_alive(worker_pid), 'backend worker survived the adapter stop')
            finally:
                if adapter.poll() is None:
                    adapter.kill()
                    adapter.wait()


if __name__ == '__main__':
    unittest.main()
