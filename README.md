# MONTI 3d Git

Klone das Repository auf den anderen Windows-Rechner. Es enthält Montis Code, die Browser-Oberfläche, den 3D-Avatar, das Aktivierungswort und vorbereitete Schnellantworten. Die großen Laufzeitdateien werden separat eingerichtet. Für die Browser-Version brauchst du kein Unreal Engine.

## Einmalig einrichten

1. Für dieses Paket sind Python 3.14 x64, Ollama, FFmpeg im PATH und das Microsoft Visual C++ x64 Redistributable vorgesehen. Für die Lippenanimation brauchst du die für diesen Aufbau vorgesehene NVIDIA-GPU mit kompatiblem Treiber und dem CUDA 12.9 Toolkit.
2. Öffne PowerShell im Repository und starte das Setup mit der Monti-Audio2Face-Laufzeit. Das Setup lädt die Piper-Stimme herunter, installiert die Python-Pakete und baut die TensorRT-Engine für die GPU in diesem Rechner.

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 -Audio2FaceZip 'C:\Pfad\Monti-Audio2Face.zip'
   ```

   Das ZIP muss auf oberster Ebene den Ordner `Audio2Face-3D-SDK` mit Montis `monti-export.exe`, dem Mark-Modell und TensorRT enthalten. Sobald das ZIP auf einem internen Server liegt, kannst du stattdessen `-Audio2FaceUrl` mit dessen Download-Adresse verwenden. Für einen separat kopierten SDK-Ordner gibt es `-Audio2FaceDirectory` mit dem vollständigen Pfad zum Ordner.

3. Öffne die beim Setup erstellte `config.yaml`. Trage unter `knowledge_graph` die Verbindungsdaten deiner vorhandenen ArangoDB mit dem Monti-Wissensgraphen ein. Die Datenbank muss laufen. Monti fragt sie live ab.
4. Starte Ollama. Falls Gemma auf dem Rechner noch fehlt, lade es mit `ollama pull gemma4:e2b`. Für den optionalen Start mit `-GroundedQwen` brauchst du zusätzlich `qwen2.5:1.5b`. Whisper und MiniLM verwenden beim Start den normalen Hugging-Face-Cache. Wenn sie dort fehlen, benötigen sie beim ersten Start Internetzugang.

## Monti starten

Für die Neon-Brille wird zusätzlich Python 3.12 x64 verwendet. Führe einmalig `powershell -NoProfile -ExecutionPolicy Bypass -File .\setup-neon.ps1` aus. Starte dann mit eingeschalteter Brille und Companion-Gerät in einem eigenen PowerShell-Fenster aus diesem Ordner:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\start-neon.ps1
```

Warte auf `Neon connected!`. Starte Monti in einem zweiten PowerShell-Fenster aus demselben Ordner:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\start-monti.ps1
```

Öffne danach [Monti im Browser](http://127.0.0.1:8766/). „Wer bist du?“ testet die vorbereitete Schnellantwort. Eine bekannte Montagefrage testet zusätzlich ArangoDB und Ollama. Beende Monti im Terminal mit **Strg+C**.

Unter **Neon Sicht** findest du das Brillenbild und darunter die Arbeitsplatzkamera. Beide Bildanalysen verwenden standardmäßig `qwen3-vl:4b-instruct`. Installiere das Modell bei Bedarf mit `ollama pull qwen3-vl:4b-instruct`. Die Arbeitsplatzkamera speichert Analyseereignisse lokal in `camera-state`. Der Kamera- und der Neon-Dienst können getrennt genutzt werden.

## Mit Git übertragen

Die Datei `.gitignore` lässt die lokale `config.yaml`, die großen Modell-Downloads und die Audio2Face-Laufzeit aus Git heraus. ArangoDB-Daten und Zugangsdaten richtest du auf dem Zielrechner ein.
