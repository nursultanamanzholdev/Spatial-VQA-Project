const photo = document.querySelector("#photo");
const preview = document.querySelector("#preview");
const question = document.querySelector("#question");
const output = document.querySelector("#answer");
const ask = document.querySelector("#ask");
let objectUrl;

fetch("/model").then(response => response.json()).then(model => {
  document.querySelector("#model").textContent = model.model;
}).catch(() => { output.textContent = "Could not connect to the local server."; });

photo.addEventListener("change", () => {
  const image = photo.files[0];
  if (!image) return;
  if (objectUrl) URL.revokeObjectURL(objectUrl);
  objectUrl = URL.createObjectURL(image);
  preview.src = objectUrl;
  preview.alt = image.name;
  document.querySelector("#credit").textContent = image.name;
  question.value = "";
  output.textContent = "";
  question.focus();
});

document.querySelector("#form").addEventListener("submit", async event => {
  event.preventDefault();
  ask.disabled = photo.disabled = question.disabled = true;
  output.textContent = "Generating answer…";
  try {
    const input = photo.files[0] || await (await fetch("/apollo.jpg")).blob();
    const response = await fetch("/answer", {
      method: "POST",
      headers: { "X-Question": encodeURIComponent(question.value) },
      body: input
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "The request failed.");
    output.textContent = result.completed ? result.answer : "The model did not return a completed answer.";
  } catch (error) {
    output.textContent = error.message;
  } finally {
    ask.disabled = photo.disabled = question.disabled = false;
  }
});
