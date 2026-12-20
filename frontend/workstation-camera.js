(() => {
    const video = document.getElementById("workstationVideo");
    const toggle = document.getElementById("workstationToggle");
    const device = document.getElementById("workstationDevice");
    const description = document.getElementById("workstationDescription");
    const state = document.getElementById("workstationState");
    const advice = document.getElementById("workstationAdvice");
    const canvas = document.createElement("canvas");
    let active;

    async function request(action, body, options = {}) {
        const response = await fetch("/workstation-camera/" + action, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(body),
            ...options
        });
        const result = await response.json();
        if (!response.ok) throw new Error(result.error || "Die Bildanalyse ist fehlgeschlagen.");
        return result;
    }

    function endSession(sessionId) {
        if (sessionId) request("stop", { session_id: sessionId }, { keepalive: true }).catch(() => {});
    }

    function stop(message = "Wartet auf die Kamera.") {
        if (!active) return;
        const run = active;
        active = null;
        delete video.dataset.sessionId;
        clearTimeout(run.timer);
        run.controller.abort();
        run.stream?.getTracks().forEach(track => track.stop());
        endSession(run.sessionId);
        video.srcObject = null;
        video.hidden = true;
        toggle.checked = false;
        description.textContent = "Starte die Kamera, um zu beginnen.";
        state.textContent = "Monti bereit";
        advice.textContent = message;
    }

    async function sample(run) {
        if (active !== run) return;
        let delay = 300;
        if (video.readyState >= 2 && video.videoWidth) {
            const start = performance.now();
            const scale = Math.min(1, 1280 / Math.max(video.videoWidth, video.videoHeight));
            canvas.width = Math.round(video.videoWidth * scale);
            canvas.height = Math.round(video.videoHeight * scale);
            canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
            try {
                const result = await request("frame", {
                    session_id: run.sessionId,
                    sequence: run.sequence++,
                    captured_at: new Date().toISOString(),
                    image: canvas.toDataURL("image/jpeg", 0.88)
                }, { signal: run.controller.signal });
                if (active !== run) return;
                description.textContent = result.description || "Noch keine klare Beobachtung.";
                const hint = result.intervention?.needed ? result.intervention : result.latest_speech;
                const currentHint = hint && (!hint.expires_at || Date.parse(hint.expires_at) > Date.now());
                state.textContent = currentHint ? "Monti Hinweis" : "Monti beobachtet";
                advice.textContent = currentHint ? hint.text : result.guide?.headline || "Beobachtet den Arbeitsplatz.";
                delay = Math.max(0, 3000 - (performance.now() - start));
            } catch (error) {
                if (active !== run) return;
                state.textContent = "Analyse nicht verfügbar";
                description.textContent = "Kein aktuelles Analyseergebnis.";
                advice.textContent = error.message;
                delay = 5000;
            }
        }
        run.timer = setTimeout(() => sample(run), delay);
    }

    async function start(deviceId) {
        stop();
        const run = { controller: new AbortController(), sequence: 0 };
        active = run;
        toggle.checked = true;
        advice.textContent = "Kamera wird geöffnet …";
        try {
            if (!navigator.mediaDevices?.getUserMedia) throw new Error("Öffne Monti über localhost oder HTTPS.");
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { width: { ideal: 1280 }, ...(deviceId ? { deviceId: { exact: deviceId } } : {}) },
                audio: false
            });
            if (active !== run) {
                stream.getTracks().forEach(track => track.stop());
                return;
            }
            run.stream = stream;
            const track = stream.getVideoTracks()[0];
            track.onended = () => { if (active === run) stop("Kamera getrennt."); };
            video.srcObject = stream;
            await video.play();
            const cameras = (await navigator.mediaDevices.enumerateDevices()).filter(item => item.kind === "videoinput");
            if (active !== run) return;
            video.hidden = false;
            device.replaceChildren(...cameras.map((item, index) => new Option(item.label || `Kamera ${index + 1}`, item.deviceId)));
            device.value = track.getSettings().deviceId || "";
            device.hidden = cameras.length < 2;
            description.textContent = "Das erste Bild wird analysiert …";
            advice.textContent = "Wartet auf die erste Analyse.";
            const session = await request("start", {});
            if (active !== run) {
                endSession(session.session_id);
                return;
            }
            run.sessionId = session.session_id;
            video.dataset.sessionId = run.sessionId;
            sample(run);
        } catch (error) {
            if (active === run) stop(error.name === "NotAllowedError" ? "Bitte erlaube den Kamerazugriff." : error.message);
        }
    }

    toggle.addEventListener("change", () => toggle.checked ? start(device.value) : stop());
    device.addEventListener("change", () => { if (active) start(device.value); });
    document.getElementById("neonPanel").addEventListener("neon-panel-closed", () => stop());
    window.addEventListener("pagehide", () => stop());
})();
