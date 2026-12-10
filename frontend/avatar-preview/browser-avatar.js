import * as THREE from 'three';
import { GLTFLoader } from './vendor/loaders/GLTFLoader.js';

const idlePoses = [
    // Seconds, head pitch, head yaw, lip pucker.
    [0, 0, 0, 0],
    [0.7, 0, -0.30, 0],
    [1.5, -0.22, 0, 0],
    [2.3, 0, 0.30, 0],
    [3.1, 0.20, 0, 0],
    [3.8, 0, 0, 0],
    [4.1, 0, 0, 0.9],
    [4.35, 0, 0, 0.9],
    [4.8, 0, 0, 0],
];

function idlePose(seconds) {
    const next = idlePoses.findIndex(([time]) => time > seconds);
    if (seconds <= 0 || next < 0) return idlePoses[0].slice(1);
    const [start, ...from] = idlePoses[next - 1];
    const [end, ...to] = idlePoses[next];
    const blend = THREE.MathUtils.smoothstep(seconds, start, end);
    return from.map((value, i) => THREE.MathUtils.lerp(value, to[i], blend));
}

export async function loadAvatar(container, isBusy) {
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(32, 1, 0.01, 100);
    scene.add(new THREE.HemisphereLight(0xffffff, 0x496581, 2.2));
    const key = new THREE.DirectionalLight(0xffeee0, 2.2);
    key.position.set(3, 4, 5);
    scene.add(key);

    const { scene: model } = await new GLTFLoader().loadAsync(
        new URL('../NEW_Monti_3d.glb', import.meta.url).href
    );
    const bounds = new THREE.Box3().setFromObject(model);
    const center = bounds.getCenter(new THREE.Vector3());
    const pivot = new THREE.Group();
    pivot.position.copy(center);
    model.position.sub(center);
    pivot.add(model);
    scene.add(pivot);
    const size = bounds.getSize(new THREE.Vector3());
    const halfAngle = THREE.MathUtils.degToRad(camera.fov / 2);
    const distance = Math.max(size.x, size.y) * 0.51 / Math.tan(halfAngle) + size.z / 2;
    camera.position.copy(center).z += distance;
    camera.far = distance + size.length() * 2;
    camera.updateProjectionMatrix();
    camera.lookAt(center);
    container.append(renderer.domElement);

    const meshes = [];
    model.traverse(mesh => {
        if (mesh.morphTargetDictionary) meshes.push(mesh);
    });
    const draw = () => renderer.render(scene, camera);
    let needsDraw = true;
    new ResizeObserver(() => {
        renderer.setSize(container.clientWidth, container.clientHeight, false);
        needsDraw = true;
    }).observe(container);

    const eyelids = [];
    const lips = [];
    for (const mesh of meshes) {
        for (const name of ['eyeBlinkLeft', 'eyeBlinkRight']) {
            const index = mesh.morphTargetDictionary[name];
            if (index !== undefined) eyelids.push({ mesh, index });
        }
        const index = mesh.morphTargetDictionary.mouthPucker;
        if (index !== undefined) lips.push({ mesh, index });
    }

    let updateSpeech = null;
    let blinkAt = performance.now() + 2000 + Math.random() * 2000;
    let wasBlinking = false;
    let idleSince = performance.now();
    let idleAnimationStarted = null;
    let wasBusy = false;
    let previousPose = [0, 0, 0];

    function withFaceWeights(targets, weight) {
        return targets.map(({ mesh, index }) => {
            const original = mesh.morphTargetInfluences[index];
            mesh.morphTargetInfluences[index] = Math.max(original, weight);
            return () => { mesh.morphTargetInfluences[index] = original; };
        });
    }

    function renderFrame(now) {
        requestAnimationFrame(renderFrame);
        const busy = Boolean(updateSpeech || isBusy());
        if (busy || wasBusy) {
            idleSince = now;
            idleAnimationStarted = null;
        } else if (idleAnimationStarted === null && now - idleSince >= 45000) {
            idleAnimationStarted = now;
        }
        wasBusy = busy;
        const pose = idlePose(idleAnimationStarted === null ? 0 : (now - idleAnimationStarted) / 1000);
        const poseChanged = pose.some((value, i) => value !== previousPose[i]);
        previousPose = pose;
        const progress = (now - blinkAt) / 180;
        const blinking = progress >= 0 && progress < 1;
        if (progress >= 1) blinkAt = now + 2500 + Math.random() * 3500;
        if (!needsDraw && !updateSpeech && !blinking && !wasBlinking && !poseChanged) return;
        needsDraw = false;

        updateSpeech?.();
        wasBlinking = blinking;
        const [pitch, yaw, pucker] = pose;
        pivot.rotation.set(pitch, yaw, 0);
        const restoreEyes = blinking ? withFaceWeights(eyelids, Math.sin(Math.PI * progress)) : [];
        const restoreLips = pucker ? withFaceWeights(lips, pucker) : [];
        draw();
        for (const restore of restoreEyes) restore();
        for (const restore of restoreLips) restore();
    }
    requestAnimationFrame(renderFrame);

    return function animate(audio, { names, frames }) {
        const targets = [];
        for (const mesh of meshes) {
            names.forEach((name, column) => {
                const index = mesh.morphTargetDictionary[name];
                if (index !== undefined) targets.push({ mesh, index, column });
            });
        }
        let index = 0;
        function step() {
            while (index + 1 < frames.length && frames[index + 1][0] <= audio.currentTime) index++;
            for (const target of targets) {
                target.mesh.morphTargetInfluences[target.index] = frames[index][target.column + 1];
            }
        }
        updateSpeech = step;
        return () => {
            if (updateSpeech !== step) return;
            updateSpeech = null;
            for (const { mesh, index } of targets) mesh.morphTargetInfluences[index] = 0;
            draw();
        };
    };
}
