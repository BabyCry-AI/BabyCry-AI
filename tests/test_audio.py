import unittest
import numpy as np

from src.audio import audio_quality
from src.audio import preprocess_audio
from src.model import get_models


class TestAudio(unittest.TestCase):

    def test_silent_audio(self):

        audio = np.zeros(16000)

        result = audio_quality(
            audio,
            16000
        )

        self.assertEqual(
            result["status"],
            "silent"
        )

    def test_short_audio(self):

        audio = np.ones(100)

        result = audio_quality(
            audio,
            16000
        )

        self.assertEqual(
            result["status"],
            "too_short"
        )

    def test_reject_silence(self):

        audio = np.zeros(16000)

        with self.assertRaises(ValueError):

            preprocess_audio(
                audio,
                16000
            )

    def test_models(self):

        models = get_models()

        self.assertEqual(
            len(models),
            4
        )

        self.assertIn("B0", models)
        self.assertIn("B1", models)
        self.assertIn("B2", models)
        self.assertIn("B3", models)


if __name__ == "__main__":

    unittest.main()