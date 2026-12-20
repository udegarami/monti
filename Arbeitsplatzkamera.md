# Arbeitsplatzkamera in Monti

Im Menü **Neon Sicht** steht unter dem Livebild der Brille die **Arbeitsplatzkamera**. Klicke auf **Kamera starten**, erlaube den Kamerazugriff und wähle bei mehreren Geräten die Arbeitsplatzkamera aus. Unter **Was Monti sieht** erscheint die Beschreibung. Darunter zeigt Monti den Beobachtungsstand oder einen Hinweis. Mit **Kamera stoppen** oder beim Schließen des Panels endet die Aufnahme.

Die Kamera sendet in der Regel alle drei Sekunden ein Bild an Montis lokalen Server. Während einer Analyse wartet sie mit dem nächsten Bild. Die Analyse verwendet den Beobachtungs- und Montagemonitor aus `monti-main.zip` mit dessen Saarpolygon-Anleitungspaket. Erkannte Arbeitsschritte und Hinweise sind Beobachtungen. Verdeckte oder sicherheitsrelevante Montagemerkmale brauchen weiterhin eine Prüfung durch die Mitarbeitenden. Bilder werden standardmäßig nur im Speicher verarbeitet. Der Monitor speichert Analyseereignisse lokal in `camera-state/camera.sqlite3`.

## Installieren und starten

```powershell
ollama pull qwen3-vl:4b-instruct
powershell -NoProfile -ExecutionPolicy Bypass -File .\start-monti.ps1
```

Ollama muss laufen. Das Bildmodell ist standardmäßig `qwen3-vl:4b-instruct`. Für die Bewertung von Auffälligkeiten verwendet der Monitor standardmäßig `gemma4:e2b`. Die Kamera-Einstellungen `MONTI_CAMERA_VLM`, `MONTI_CAMERA_COACH` und `MONTI_CAMERA_OLLAMA_URL` können in PowerShell vor dem Start gesetzt werden. Montis Brillenbild und die ArangoDB-Antworten laufen weiterhin über ihre bestehenden Verbindungen.

Die importierten Module und die mitgelieferte Apache-2.0-Lizenz stehen in `workstation_vision`. Die Integration verwendet den lokalen Modus, ohne Cloud-Modellauswahl, Lernoberfläche oder automatische Sprachausgabe für Kamerahinweise.

Unter **Neon Sicht** kannst du **Neon-Brille verwenden** ausschalten. Dann enden der Neon-Stream im Browser und die Brillenanalyse für neue Fragen. Wenn Neon aus oder nicht erreichbar ist, verwendet Monti die letzte Arbeitsplatzanalyse derselben Browser-Sitzung, sofern das Bild höchstens zehn Sekunden alt ist. Die Arbeitsplatzkamera muss dazu gestartet sein. Ohne aktuelle Beschreibung beantwortet Monti die Frage ohne Bildkontext. Die Arbeitsplatzanalyse bleibt im Kamerapanel sichtbar. Der Neon-Proxy leitet den MJPEG-Stream mit bis zu 30 Bildern pro Sekunde weiter.
