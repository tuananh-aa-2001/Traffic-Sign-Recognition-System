// Oberfläche des Demonstrators: Foto laden, Schildmast umrahmen, Ausschnitt an /api/erkennen schicken.
"use strict";

const $ = (id) => document.getElementById(id);
const leinwand = $("leinwand");
const ctx = leinwand.getContext("2d");
const buehne = $("buehne");

let foto = null;        // geladenes Bild (HTMLImageElement)
let massstab = 1;       // Bildpixel -> Leinwandpixel
let rahmen = null;      // Auswahl in Bildpixeln {x, y, w, h}
let start = null;       // Startpunkt beim Ziehen
let label = null;       // Label des gewählten Testbeispiels (sonst null)

const prozent = (p) => `${Math.round(p * 100)} %`;

// ---------------------------------------------------------------- Foto laden und zeichnen
function ladeFoto(url) {
  return new Promise((fertig, fehler) => {
    const img = new Image();
    img.onload = () => {
      foto = img;
      rahmen = null;
      buehne.classList.remove("leer");
      zeichneNeu();
      $("erkennen").disabled = false;
      $("zuruecksetzen").disabled = false;
      fertig();
    };
    img.onerror = fehler;
    img.src = url;
  });
}

function zeichneNeu() {
  if (!foto) return;
  const breite = buehne.clientWidth, hoehe = buehne.clientHeight;
  massstab = Math.min(breite / foto.naturalWidth, hoehe / foto.naturalHeight, 4);
  leinwand.width = Math.round(foto.naturalWidth * massstab);
  leinwand.height = Math.round(foto.naturalHeight * massstab);
  ctx.drawImage(foto, 0, 0, leinwand.width, leinwand.height);
  if (rahmen) {
    const r = { x: rahmen.x * massstab, y: rahmen.y * massstab, w: rahmen.w * massstab, h: rahmen.h * massstab };
    ctx.fillStyle = "rgba(0, 0, 0, 0.55)";                         // außerhalb der Auswahl abdunkeln
    ctx.fillRect(0, 0, leinwand.width, r.y);
    ctx.fillRect(0, r.y + r.h, leinwand.width, leinwand.height - r.y - r.h);
    ctx.fillRect(0, r.y, r.x, r.h);
    ctx.fillRect(r.x + r.w, r.y, leinwand.width - r.x - r.w, r.h);
    ctx.strokeStyle = "#00a8a3";
    ctx.lineWidth = 2;
    ctx.strokeRect(r.x, r.y, r.w, r.h);
  }
}

// ---------------------------------------------------------------- Schildmast umrahmen
function bildpunkt(ev) {
  const b = leinwand.getBoundingClientRect();
  const x = (ev.clientX - b.left) * (leinwand.width / b.width) / massstab;
  const y = (ev.clientY - b.top) * (leinwand.height / b.height) / massstab;
  return { x: Math.max(0, Math.min(foto.naturalWidth, x)), y: Math.max(0, Math.min(foto.naturalHeight, y)) };
}

leinwand.addEventListener("pointerdown", (ev) => {
  if (!foto) return;
  leinwand.setPointerCapture(ev.pointerId);
  start = bildpunkt(ev);
});
leinwand.addEventListener("pointermove", (ev) => {
  if (!start) return;
  const p = bildpunkt(ev);
  rahmen = { x: Math.min(start.x, p.x), y: Math.min(start.y, p.y), w: Math.abs(p.x - start.x), h: Math.abs(p.y - start.y) };
  zeichneNeu();
});
leinwand.addEventListener("pointerup", () => {
  start = null;
  if (rahmen && (rahmen.w < 8 || rahmen.h < 8)) rahmen = null;   // ein Klick ist keine Auswahl
  zeichneNeu();
});
$("zuruecksetzen").addEventListener("click", () => { rahmen = null; zeichneNeu(); });
window.addEventListener("resize", zeichneNeu);

// Datei wählen oder hineinziehen
$("datei").addEventListener("change", (ev) => {
  const f = ev.target.files[0];
  if (f) { markiereBeispiel(null); ladeFoto(URL.createObjectURL(f)); }
});
["dragenter", "dragover"].forEach((t) => buehne.addEventListener(t, (ev) => { ev.preventDefault(); buehne.classList.add("ziehen"); }));
["dragleave", "drop"].forEach((t) => buehne.addEventListener(t, () => buehne.classList.remove("ziehen")));
buehne.addEventListener("drop", (ev) => {
  ev.preventDefault();
  const f = ev.dataTransfer.files[0];
  if (f && f.type.startsWith("image/")) { markiereBeispiel(null); ladeFoto(URL.createObjectURL(f)); }
});

// ---------------------------------------------------------------- Erkennen
function ausschnitt() {
  const r = rahmen || { x: 0, y: 0, w: foto.naturalWidth, h: foto.naturalHeight };
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(r.w));
  c.height = Math.max(1, Math.round(r.h));
  c.getContext("2d").drawImage(foto, r.x, r.y, r.w, r.h, 0, 0, c.width, c.height);
  return new Promise((ok) => c.toBlob(ok, "image/png"));
}

async function erkennen() {
  const knopf = $("erkennen");
  knopf.disabled = true;
  knopf.classList.add("laeuft");
  try {
    const form = new FormData();
    form.append("bild", await ausschnitt(), "ausschnitt.png");
    form.append("gradcam", $("gradcam").checked);
    const res = await fetch("/api/erkennen", { method: "POST", body: form });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    zeigeErgebnis(await res.json());
  } catch (fehler) {
    $("leerhinweis").textContent = `Fehler: ${fehler.message}`;
    $("leerhinweis").hidden = false;
    $("inhalt").hidden = true;
  } finally {
    knopf.disabled = false;
    knopf.classList.remove("laeuft");
  }
}
$("erkennen").addEventListener("click", erkennen);

// ---------------------------------------------------------------- Ergebnis anzeigen
function element(tag, klasse, text) {
  const e = document.createElement(tag);
  if (klasse) e.className = klasse;
  if (text !== undefined) e.textContent = text;
  return e;
}

function balken(eintrag, erst) {
  const z = element("div", erst ? "balken erst" : "balken");
  z.append(element("span", "name", eintrag.name));
  const spur = element("span", "spur");
  const fuell = element("span", "fuell");
  fuell.style.width = prozent(eintrag.p).replace(" ", "");
  spur.append(fuell);
  z.append(spur, element("span", "wert", prozent(eintrag.p)));
  return z;
}

function zeigeErgebnis(e) {
  $("leerhinweis").hidden = true;
  $("inhalt").hidden = false;
  $("warnung").hidden = !e.unsicher;
  $("label").hidden = !label;
  if (label) {
    $("label").replaceChildren(element("b", "", "Label im Testsatz:"), document.createTextNode(label));
  }

  $("haupt").replaceChildren(...e.haupt.map((h, i) => balken(h, i === 0)));

  $("vorhanden").textContent = `– Zusatzschild ${e.zusatz_vorhanden >= 0.5 ? "erkannt" : "nicht erkannt"} (${prozent(e.zusatz_vorhanden)})`;
  const chips = e.zusatz.length
    ? e.zusatz.map((z) => { const c = element("span", "chip", z.name); c.append(element("span", "", prozent(z.p))); return c; })
    : [element("span", "chip keins", "kein Zusatzzeichen")];
  $("zusatz").replaceChildren(...chips);
  $("knapp").textContent = e.zusatz_knapp.length
    ? "Knapp unter der Schwelle von 50 %: " + e.zusatz_knapp.map((z) => `${z.name} (${prozent(z.p)})`).join(", ")
    : "";

  const r = e.regel;
  $("regeltext").textContent = r.text;
  const zeilen = [["gilt für", r.gilt_fuer.join(", "), "gilt"], ["ausgenommen", r.ausgenommen.join(", ") || "–"],
    ["nicht betroffen", r.nicht_betroffen.join(", ") || "–"]];
  r.bedingungen.forEach((b) => zeilen.push(["Bedingung", b]));
  r.hinweise.forEach((h) => zeilen.push(["Hinweis", h]));
  if (r.unklar.length) zeilen.push(["unklar", r.unklar.join(", ")]);
  $("regel").replaceChildren(...zeilen.flatMap(([k, v, kl]) => [element("dt", "", k), element("dd", kl || "", v)]));

  $("camblock").hidden = !e.gradcam;
  if (e.gradcam) $("cam").src = e.gradcam;
}

// ---------------------------------------------------------------- Beispiele und Modellinfo
function markiereBeispiel(knopf, text = null) {
  label = text;
  document.querySelectorAll(".beispiele button").forEach((b) => b.classList.toggle("aktiv", b === knopf));
}

async function ladeBeispiele() {
  const liste = await (await fetch("/api/beispiele", { cache: "no-store" })).json();   // bei jedem Laden neu gezogen
  $("beispiele").replaceChildren(...liste.map((b) => {
    const knopf = element("button");
    knopf.title = b.label;
    const img = element("img");
    img.src = b.url;
    img.alt = b.label;
    img.loading = "lazy";
    knopf.append(img);
    knopf.addEventListener("click", async () => {
      markiereBeispiel(knopf, b.label);
      await ladeFoto(b.url);
      erkennen();
    });
    return knopf;
  }));
}

fetch("/api/info").then((r) => r.json()).then((i) => {
  $("modell").textContent = `Modell A · ResNet-18 · bestes Modell aus Epoche ${i.epoche} · ${i.n_haupt} Hauptschilder, ${i.n_zusatz} Zusatzzeichen`;
});
ladeBeispiele();
