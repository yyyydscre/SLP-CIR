import "./scene-3d.js";

try {
  const scene = window.AuvScene3D.create({ canvas: document.getElementById("missionScene3d") });
  const draw = () => scene.setReplay(window.SlpReplay.frame());
  window.addEventListener("slp-replay-frame", draw);
  draw();
  for (const button of document.querySelectorAll("[data-view]")) {
    button.addEventListener("click", () => scene.preset(button.dataset.view));
  }
} catch (error) {
  const status = document.getElementById("sceneStatus");
  status.hidden = false;
  status.textContent = "三维场景初始化失败，请检查浏览器的 WebGL 支持。";
  console.error(error);
}
