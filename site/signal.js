const panel = document.querySelector(".signal");
const canvas = panel.querySelector("canvas");
const context = canvas.getContext("2d");
const buttons = [...panel.querySelectorAll("[data-signal]")];
const caption = panel.querySelector("figcaption");
let mode = "rest";

function draw() {
  if (!context) return;
  const { width, height } = canvas.getBoundingClientRect();
  const ratio = Math.min(window.devicePixelRatio || 1, 3);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  context.scale(ratio, ratio);
  context.fillStyle = "#18201c";
  context.fillRect(0, 0, width, height);
  context.strokeStyle = "#314138";
  context.beginPath();
  for (let index = 1; index < 8; index++) {
    const x = width * index / 8;
    context.moveTo(x, 0);
    context.lineTo(x, height);
  }
  for (let index = 1; index < 6; index++) {
    const y = height * index / 6;
    context.moveTo(0, y);
    context.lineTo(width, y);
  }
  context.stroke();

  ["#83bbac", "#ec9d79", "#e7ed73"].forEach((color, channel) => {
    context.strokeStyle = color;
    context.lineWidth = channel === 2 ? 2 : 1.2;
    context.beginPath();
    for (let index = 0; index <= 320; index++) {
      const t = index / 320;
      const noise = Math.sin(t * 131 + channel) * .022 + Math.sin(t * 271 + channel * 3) * .012;
      const pulse = Math.exp(-Math.pow((t - .48 - channel * .04) * 5.5, 2));
      const response = mode === "motion"
        ? pulse * (.36 + channel * .05) * Math.sin(t * (30 + channel * 8) + channel)
        : .025 * Math.sin(t * 45 + channel);
      const y = height * (.5 + (channel - 1) * .18 + noise + response);
      if (index === 0) context.moveTo(0, y);
      else context.lineTo(t * width, y);
    }
    context.stroke();
  });
}

for (const button of buttons) {
  button.addEventListener("click", () => {
    mode = button.dataset.signal;
    for (const option of buttons) option.setAttribute("aria-pressed", String(option === button));
    caption.textContent = mode === "motion"
      ? "Illustrative motion changes three frequency channels by different amounts."
      : "A stationary baseline at three simulated RF frequencies.";
    draw();
  });
}

new ResizeObserver(draw).observe(canvas);
draw();
