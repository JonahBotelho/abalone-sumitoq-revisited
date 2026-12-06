import importlib
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock


class RuntimeImportTests(unittest.TestCase):
    def test_duel_main_preflights_missing_native_extension(self):
        duel = importlib.import_module("abalone.eval.duel")

        with mock.patch("abalone.eval.duel.native.is_available", return_value=False), mock.patch.object(
            duel,
            "_run_all_opponents_games",
        ) as run_games, self.assertRaises(SystemExit) as exc_info:
            duel.main(["--agent", "default", "--all-opponents"])

        self.assertIn("Native engine not built for this branch.", str(exc_info.exception))
        self.assertIn("Build it first:", str(exc_info.exception))
        run_games.assert_not_called()

    def test_core_modules_import_cleanly_in_fresh_process(self):
        repo_root = Path(__file__).resolve().parents[1]
        script = "\n".join(
            [
                "import sys",
                f"sys.path.insert(0, {repo_root.as_posix()!r})",
                "import abalone.native",
                "import abalone.state_space",
                "import abalone.ai.heuristics",
                "import abalone.ai.presets",
                "import abalone.ai.registry",
                "import abalone.ai.minimax",
                "import abalone.game.validator",
                "import abalone.eval.runner",
                "import abalone.eval.match",
                "import abalone.eval.duel",
            ]
        )

        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr or result.stdout)


if __name__ == "__main__":
    unittest.main()
