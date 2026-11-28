from clipsai.transcribe.transcription import Transcription
from clipsai.transcribe.whisper_transcriber import words_to_char_info


def test_words_to_char_info_builds_valid_transcription():
    words = [
        {"word": " Cześć", "start": 0.0, "end": 0.5},
        {"word": " ludzie.", "start": 0.6, "end": 1.0},
        {"word": " Dzisiaj", "start": 1.5, "end": 2.0},
        {"word": " GTA.", "start": 2.0, "end": 2.4},
    ]
    char_info = words_to_char_info(words)
    assert "".join(c["char"] for c in char_info) == "Cześć ludzie. Dzisiaj GTA."
    assert char_info[0]["start_time"] == 0.0
    assert char_info[-1]["end_time"] == 2.4

    transcription = Transcription(
        {
            "source_software": "openai-whisper",
            "time_created": "2026-11-28 12:00:00.000000",
            "language": "pl",
            "num_speakers": None,
            "char_info": char_info,
        }
    )
    assert [w.text for w in transcription.words] == [
        "Cześć",
        "ludzie.",
        "Dzisiaj",
        "GTA.",
    ]
    assert transcription.words[2].start_time == 1.5
