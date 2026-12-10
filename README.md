# MONTI 3d Git

Kopiere den gesamten Ordner auf den anderen Windows-Rechner. Er enthält den aktuellen Monti-Code, die Browser-Oberfläche, den 3D-Avatar, die Piper-Stimme, das Aktivierungswort, vorbereitete Schnellantworten und die Audio2Face-Laufzeit. Für die Browser-Version brauchst du kein Unreal Engine.

## Einmalig einrichten

1. Für dieses Paket sind Python 3.14 x64, Ollama, FFmpeg im PATH und das Microsoft Visual C++ x64 Redistributable vorgesehen. Für die Lippenanimation brauchst du die für diesen Aufbau vorgesehene NVIDIA-GPU mit kompatiblem Treiber und dem CUDA 12.9 Toolkit.
2. Öffne PowerShell im kopierten Ordner und führe das Setup aus. Es installiert die Python-Pakete und baut die TensorRT-Engine für die GPU in diesem Rechner.

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1
   ```

3. Öffne die beim Setup erstellte `config.yaml`. Trage unter `knowledge_graph` die Verbindungsdaten deiner vorhandenen ArangoDB mit dem Monti-Wissensgraphen ein. Die Datenbank muss laufen. Monti fragt sie live ab.
4. Starte Ollama. Falls Gemma auf dem Rechner noch fehlt, lade es mit `ollama pull gemma4:e2b`. Für den optionalen Start mit `-GroundedQwen` brauchst du zusätzlich `qwen2.5:1.5b`. Whisper und MiniLM verwenden beim Start den normalen Hugging-Face-Cache. Wenn sie dort fehlen, benötigen sie beim ersten Start Internetzugang.

## Monti starten

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\start-monti.ps1
```

Öffne danach [Monti im Browser](http://127.0.0.1:8766/). „Wer bist du?“ testet die vorbereitete Schnellantwort. Eine bekannte Montagefrage testet zusätzlich ArangoDB und Ollama. Beende Monti im Terminal mit **Strg+C**.

## Mit Git übertragen

Die Datei `.gitignore` lässt die lokale `config.yaml`, heruntergeladene Modelle und die große Audio2Face-Laufzeit aus Git heraus. Wenn du auf dem Zielrechner nur einen Git-Checkout hast, kopiere den mitgelieferten Ordner `Audio2Face-3D-SDK` separat in diesen Checkout. ArangoDB-Daten und Zugangsdaten gehören zu deiner Installation auf dem Zielrechner.
