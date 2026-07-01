const viewer = document.getElementById("parallaxViewer");
const slider = document.getElementById("liveParallaxSlider");
const label = document.getElementById("parallaxValue");

let sensitivity = 140;
let lastX = 0;
let lastY = 0;

if (slider) {
    sensitivity = parseFloat(slider.value);
    slider.addEventListener("input", () => {
        sensitivity = parseFloat(slider.value);
        label.innerText = sensitivity;
        if (viewer) moveLayers(lastX, lastY);
    });
}

function moveLayers(xRatio, yRatio) {
    if (!viewer) return;

    lastX = xRatio;
    lastY = yRatio;

    const layers = viewer.querySelectorAll(".layer");

    layers.forEach(layer => {
        const depth = parseFloat(layer.dataset.depth || "0.1");
        const moveX = xRatio * depth * sensitivity;
        const moveY = yRatio * depth * sensitivity;
        const scaleAmount = 1 + (sensitivity / 2500);
        layer.style.transform = `translate3d(${moveX}px, ${moveY}px, 0) scale(${scaleAmount})`;
    });

    const rotationStrength = sensitivity / 25;
    viewer.style.transform = `rotateX(${-yRatio * rotationStrength}deg) rotateY(${xRatio * rotationStrength}deg)`;
}

if (viewer) {
    viewer.addEventListener("mousemove", (e) => {
        const rect = viewer.getBoundingClientRect();
        const x = (e.clientX - rect.left) / rect.width - 0.5;
        const y = (e.clientY - rect.top) / rect.height - 0.5;
        moveLayers(x, y);
    });

    viewer.addEventListener("mouseleave", () => {
        moveLayers(0, 0);
        viewer.style.transform = "rotateX(0deg) rotateY(0deg)";
    });
}
