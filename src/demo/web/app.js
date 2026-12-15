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

let vorschauUrl = null;

async function erkennen() {
  const knopf = $("erkennen");
  knopf.disabled = true;
  $("laedt").hidden = false;
  try {
    const blob = await ausschnitt();
    const form = new FormData();
    form.append("bild", blob, "ausschnitt.png");
    form.append("gradcam", $("gradcam").checked);
    const res = await fetch("/api/erkennen", { method: "POST", body: form });
    if (!res.ok) throw new Error((await res.json()).detail || res.statusText);
    if (vorschauUrl) URL.revokeObjectURL(vorschauUrl);
    vorschauUrl = URL.createObjectURL(blob);
    $("vorschau").src = vorschauUrl;
    zeigeErgebnis(await res.json());
  } catch (fehler) {
    $("fehler").textContent = `Fehler: ${fehler.message}`;
    $("fehler").hidden = false;
    $("leer").hidden = false;
    $("inhalt").hidden = true;
  } finally {
    knopf.disabled = false;
    $("laedt").hidden = true;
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
  fuell.style.width = `${(eintrag.p * 100).toFixed(1)}%`;
  spur.append(fuell);
  z.append(spur, element("span", "wert", prozent(eintrag.p)));
  return z;
}

function pillen(werte, klasse) {
  if (!werte.length) return element("span", "leer-wert", "–");
  const box = element("div", "pillen");
  box.append(...werte.map((w) => element("span", `pille ${klasse}`, w)));
  return box;
}

function zeigeErgebnis(e) {
  $("leer").hidden = true;
  $("fehler").hidden = true;
  $("inhalt").hidden = false;
  $("warnung").hidden = !e.unsicher;
  if (e.unsicher) {
    $("warnung").replaceChildren(element("b", "", "Unsicheres Ergebnis. "), document.createTextNode(e.gruende.join(" ") +
      (label ? "" : " Tipp: Rahmen eng um Hauptschild und alle Zusatzschilder ziehen.")));
  }

  $("hauptname").textContent = e.haupt[0].name;
  $("hauptp").textContent = prozent(e.haupt[0].p);
  const chips = e.zusatz.length
    ? e.zusatz.map((z) => { const c = element("span", "chip", z.name); c.append(element("span", "", prozent(z.p))); return c; })
    : [element("span", "chip keins", "kein Zusatzzeichen")];
  $("zusatz").replaceChildren(...chips);

  const r = e.regel;
  $("regeltext").textContent = r.text;
  const zeilen = [["gilt für", pillen(r.gilt_fuer, "gilt")],
                  ["ausgenommen", pillen(r.ausgenommen, "ausgenommen")],
                  ["nicht betroffen", pillen(r.nicht_betroffen, "nicht")]];
  r.bedingungen.forEach((b) => zeilen.push(["Bedingung", element("span", "", b)]));
  r.hinweise.forEach((h) => zeilen.push(["Hinweis", element("span", "", h)]));
  if (r.unklar.length) zeilen.push(["unklar", element("span", "", r.unklar.join(", "))]);
  $("regel").replaceChildren(...zeilen.flatMap(([k, inhalt]) => [element("span", "schluessel", k), inhalt]));

  $("camblock").hidden = !e.gradcam;
  if (e.gradcam) $("cam").src = e.gradcam;

  $("label").hidden = !label;
  if (label) $("label").replaceChildren(element("b", "", "Label im Testsatz:"), document.createTextNode(label));

  $("haupt").replaceChildren(...e.haupt.map((h, i) => balken(h, i === 0)));
  $("vorhanden").textContent = `Zusatzschild ${e.zusatz_vorhanden >= 0.5 ? "erkannt" : "nicht erkannt"} (${prozent(e.zusatz_vorhanden)}); ein Zusatzzeichen zählt ab 50 %.`;
  $("knapp").textContent = e.zusatz_knapp.length
    ? "Knapp darunter: " + e.zusatz_knapp.map((z) => `${z.name} (${prozent(z.p)})`).join(", ")
    : "";
}

// ---------------------------------------------------------------- Beispiele und Modellinfo
function markiereBeispiel(knopf, text = null) {
  label = text;
  document.querySelectorAll(".beispiele button").forEach((b) => b.classList.toggle("aktiv", b === knopf));
}

async function ladeBeispiele() {
  const knopf = $("neue-beispiele");
  knopf.disabled = true;
  try {
    const liste = await (await fetch("/api/beispiele", { cache: "no-store" })).json();   // bei jedem Aufruf neu gezogen
    $("beispiele").replaceChildren(...liste.map((b) => {
      const k = element("button");
      k.title = b.label;
      const img = element("img");
      img.src = b.url;
      img.alt = b.label;
      k.append(img);
      k.addEventListener("click", async () => {
        markiereBeispiel(k, b.label);
        await ladeFoto(b.url);
        erkennen();
      });
      return k;
    }));
  } finally {
    knopf.disabled = false;
  }
}
$("neue-beispiele").addEventListener("click", ladeBeispiele);

fetch("/api/info").then((r) => r.json()).then((i) => {
  $("modell").textContent = `Modell A · ResNet-18 · Epoche ${i.epoche} · ${i.n_haupt} Hauptschilder · ${i.n_zusatz} Zusatzzeichen`;
});
ladeBeispiele().then(async () => {
  const m = location.hash.match(/^#beispiel=(\d+)$/);   // z. B. für Screenshots: Beispiel N direkt erkennen
  if (m) { await ladeFoto(`/api/beispiele/${m[1]}`); erkennen(); }
});
