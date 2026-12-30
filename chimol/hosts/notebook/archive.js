// Turn the inline archive into a short URL before emtk logs its fetch status.
(() => {
  // emtk prevents the pointer's default action. Give the embedded canvas
  // keyboard focus explicitly, otherwise Return goes to the notebook parent.
  const canvas = document.getElementById("view");
  canvas.addEventListener("pointerdown", () => canvas.focus({ preventScroll: true }), true);
  const element = document.getElementById("emtk-config");
  const embedded = JSON.parse(element.textContent);
  const binary = atob(embedded.archive.split(",", 2)[1]);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  embedded.archive = URL.createObjectURL(new Blob([bytes], { type: "application/zip" }));
  element.textContent = JSON.stringify(embedded);
})();
