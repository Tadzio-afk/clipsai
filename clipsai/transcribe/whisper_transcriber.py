"""
Transcribe audio files using OpenAI Whisper (the `openai-whisper` package,
e.g. the Tadzio-afk/whisper fork) instead of whisperx.

The result is the same `Transcription` object the `Transcriber` returns, so it
can be passed straight to `ClipFinder`.

Notes
-----
- Whisper GitHub: https://github.com/openai/whisper
- Whisper gives word-level timestamps (``word_timestamps=True``). ClipsAI works
  on characters, so each character gets a time spread evenly inside its word.
"""
# standard library imports
from datetime import datetime
import logging

# current package imports
from .exceptions import NoSpeechError
from .transcription import Transcription

# local imports
from clipsai.media.editor import MediaEditor
from clipsai.utils.pytorch import assert_valid_torch_device, get_compute_device


class WhisperTranscriber:
    """
    A class to transcribe using OpenAI Whisper.
    """

    def __init__(
        self,
        model_size: str = "small",
        device: str = None,
        fp16: bool = False,
        download_root: str = None,
    ) -> None:
        """
        Parameters
        ----------
        model_size: str
            Any model name known to `whisper.available_models()`, e.g. "tiny",
            "base", "small", "medium", "large-v3", "turbo". Default is "small".
        device: str
            PyTorch device to run on. Default is None, which auto detects it.
        fp16: bool
            Use half precision. Only helps on newer NVIDIA GPUs, so default False.
        download_root: str
            Folder to keep downloaded models in. Default is Whisper's own cache.
        """
        import whisper  # imported here so whisperx-only installs keep working

        if device is None:
            device = get_compute_device()
        assert_valid_torch_device(device)

        if model_size not in whisper.available_models():
            raise ValueError(
                "Invalid whisper model size '{}'. Must be one of: {}.".format(
                    model_size, whisper.available_models()
                )
            )

        self._whisper = whisper
        self._device = device
        self._fp16 = fp16 and device != "cpu"
        self._model_size = model_size
        self._model = whisper.load_model(
            model_size, device=device, download_root=download_root
        )

    def transcribe(
        self,
        audio_file_path: str,
        iso6391_lang_code: str or None = None,
        initial_prompt: str or None = None,
    ) -> Transcription:
        """
        Transcribes the media file

        Parameters
        ----------
        audio_file_path: str
            Absolute path to the audio or video file to transcribe.
        iso6391_lang_code: str or None
            ISO 639-1 language code, e.g. "pl". Default None detects it.
        initial_prompt: str or None
            Optional text with names/words the video uses (helps spelling).

        Returns
        -------
        Transcription
            the media file transcription
        """
        editor = MediaEditor()
        media_file = editor.instantiate_as_temporal_media_file(audio_file_path)
        media_file.assert_exists()
        media_file.assert_has_audio_stream()

        result = self._model.transcribe(
            media_file.path,
            language=iso6391_lang_code,
            word_timestamps=True,
            fp16=self._fp16,
            initial_prompt=initial_prompt,
            condition_on_previous_text=False,
            verbose=None,
        )

        words = [
            w
            for segment in result.get("segments", [])
            for w in segment.get("words", [])
            if w.get("word", "").strip()
        ]
        if len(words) == 0:
            err = "Media file '{}' contains no active speech.".format(media_file.path)
            logging.error(err)
            raise NoSpeechError(err)

        transcription_dict = {
            "source_software": "openai-whisper",
            "time_created": datetime.now(),
            "language": result.get("language") or iso6391_lang_code or "en",
            "num_speakers": None,
            "char_info": words_to_char_info(words),
        }
        return Transcription(transcription_dict)


def words_to_char_info(words: list[dict]) -> list[dict]:
    """
    Turns Whisper words ({"word", "start", "end"}) into ClipsAI char_info.

    Words are joined with single spaces (spaces get no time, like whisperx
    output) and each character's time is spread evenly inside its word.
    """
    char_info = []
    for idx, w in enumerate(words):
        text = " ".join(w["word"].split())
        start = float(w["start"])
        end = max(float(w["end"]), start)
        if idx > 0:
            char_info.append(
                {"char": " ", "start_time": None, "end_time": None, "speaker": None}
            )
        step = (end - start) / len(text)
        for i, ch in enumerate(text):
            char_info.append(
                {
                    "char": ch,
                    "start_time": round(start + i * step, 3),
                    "end_time": round(start + (i + 1) * step, 3),
                    "speaker": None,
                }
            )
    return char_info
