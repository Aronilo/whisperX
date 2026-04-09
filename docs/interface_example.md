# Interface Example

```
+--------------------------------------------------------------+
| Local WhisperX Transcriber                                   |
+--------------------------------------------------------------+
| [Upload files] [meeting.mp4] [call.wav]                      |
| Files: name | duration | ext | type | path                   |
+---------------------------+----------------------------------+
| Whisper model             | large-v3                         |
| Device                    | CUDA / CPU                       |
| Language                  | auto / ru / en / custom          |
| Diarization               | on                               |
| Min / Max speakers        | 1 / 8                            |
| Word alignment            | on                               |
| Output dir                | G:\whisperx\output               |
| [Run processing]                                             |
+--------------------------------------------------------------+
| Status: transcription / diarization / completed              |
| Log:                                                         |
|   file loaded                                                |
|   audio extraction                                           |
|   transcription                                              |
|   diarization                                                |
|   merge                                                      |
+--------------------------------------------------------------+
| Full text                                                    |
| Segments                                                     |
| [00:00:00 - 00:00:12] Speaker 1: ...                         |
| [00:00:12 - 00:00:18] Speaker 2: ...                         |
| By speaker                                                   |
| Speaker rename table                                         |
| TXT | JSON | SRT | DOCX                                      |
+--------------------------------------------------------------+
```
