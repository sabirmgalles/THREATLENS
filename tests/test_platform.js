/**
 * THREATLENS — suite de tests automatisés pour threatlens_platform.html
 *
 * Teste le dashboard *dans un vrai navigateur headless* (Playwright), pas juste
 * la syntaxe : chargement, entraînement en direct, scénario d'attaque, registre
 * d'IDs/ports (live + données réelles), export CSV, et robustesse sur fichiers
 * corrompus (vide, garbage, colonnes cassées, mauvais format).
 *
 * Usage :
 *   npm install               # installe playwright (1ère fois seulement)
 *   npx playwright install chromium   # si le navigateur n'est pas déjà présent
 *   node tests/test_platform.js
 *
 * Sort avec le code 0 si tout passe, 1 sinon (utilisable en CI).
 */

const path = require("path");
const fs = require("fs");
const { chromium } = require("playwright");

const PLATFORM_PATH = path.join(__dirname, "..", "threatlens_platform.html");
const TMP_DIR = path.join(__dirname, "_tmp_fixtures");

let pass = 0, fail = 0;
function ok(desc, cond, detail = "") {
  if (cond) { pass++; console.log(`  ✓ ${desc}`); }
  else { fail++; console.log(`  ✗ ${desc}${detail ? "  -> " + detail : ""}`); }
}
function section(title) { console.log(`\n${title}`); }

function makeFixtures() {
  fs.mkdirSync(TMP_DIR, { recursive: true });
  fs.writeFileSync(path.join(TMP_DIR, "empty.txt"), "");
  fs.writeFileSync(path.join(TMP_DIR, "garbage.txt"),
    "hello world this is not a csv\nrandom,text,here,not,enough,columns\n1,2,3\n");
  fs.writeFileSync(path.join(TMP_DIR, "malformed.txt"), [
    "abc,tcp,http,SF,xyz,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,2,0.00,0.00,0.00,0.00,1.00,0.00,0.00,150,25,0.17,0.03,0.17,0.00,0.00,0.00,0.05,0.00,normal,20",
    ",,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,",
    "0,tcp,http,SF,491,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,2,0.00,0.00,0.00,0.00,1.00,0.00,0.00,150,25,0.17,0.03,0.17,0.00,0.00,0.00,0.05,0.00,unknownlabel99,20",
  ].join("\n"));
  fs.writeFileSync(path.join(TMP_DIR, "tiny.txt"),
    "0,tcp,ftp_data,SF,491,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2,2,0.00,0.00,0.00,0.00,1.00,0.00,0.00,150,25,0.17,0.03,0.17,0.00,0.00,0.00,0.05,0.00,normal,20\n");

  // Real KDDTrain+.txt sample if present next to the project (600 real rows -> passes the 50-row min)
  const realSrc = path.join(__dirname, "..", "KDDTrain+.txt");
  const realSample = path.join(TMP_DIR, "real_sample.txt");
  if (fs.existsSync(realSrc)) {
    const lines = fs.readFileSync(realSrc, "utf8").split("\n").slice(0, 600).join("\n");
    fs.writeFileSync(realSample, lines);
  }
  return { realSampleExists: fs.existsSync(realSample), realSample };
}

// The 41-feature NSL-KDD "service" vocabulary as declared in KDDTrain+.arff.
// Used to check our SERVICE_PORT map in the page has no missing entries.
const OFFICIAL_SERVICES = [
  "aol","auth","bgp","courier","csnet_ns","ctf","daytime","discard","domain","domain_u",
  "echo","eco_i","ecr_i","efs","exec","finger","ftp","ftp_data","gopher","harvest",
  "hostnames","http","http_2784","http_443","http_8001","imap4","IRC","iso_tsap","klogin",
  "kshell","ldap","link","login","mtp","name","netbios_dgm","netbios_ns","netbios_ssn",
  "netstat","nnsp","nntp","ntp_u","other","pm_dump","pop_2","pop_3","printer","private",
  "red_i","remote_job","rje","shell","smtp","sql_net","ssh","sunrpc","supdup","systat",
  "telnet","tftp_u","tim_i","time","urh_i","urp_i","uucp","uucp_path","vmnet","whois",
  "X11","Z39_50",
];

async function withPage(browser, fn) {
  const page = await browser.newPage();
  const jsErrors = [];
  page.on("pageerror", (e) => jsErrors.push(e.message));
  page.on("crash", () => jsErrors.push("PAGE CRASHED"));
  try {
    await fn(page, jsErrors);
  } finally {
    await page.close();
  }
  return jsErrors;
}

async function main() {
  const { realSampleExists, realSample } = makeFixtures();
  const browser = await chromium.launch({ headless: true, args: ["--no-sandbox"] });

  // ---- 1. Page loads cleanly, models train, no JS errors ----
  section("1. Chargement de la page + entraînement initial");
  await withPage(browser, async (page, jsErrors) => {
    await page.goto(`file://${PLATFORM_PATH}`, { waitUntil: "load", timeout: 30000 });
    await page.waitForSelector("#loadingOverlay", { state: "hidden", timeout: 25000 });
    ok("aucune erreur JS au chargement", jsErrors.length === 0, jsErrors.join("; "));
    const title = await page.textContent("h1, .brand, header");
    ok("le dashboard THREATLENS est visible", !!title);
  });

  // ---- 2. Live scenario replay populates alerts + malicious ID/port registry ----
  section("2. Scénario d'attaque en direct -> registre IDs/ports");
  await withPage(browser, async (page, jsErrors) => {
    await page.goto(`file://${PLATFORM_PATH}`, { waitUntil: "load", timeout: 30000 });
    await page.waitForSelector("#loadingOverlay", { state: "hidden", timeout: 25000 });
    await page.click("#btnScenario");
    await page.waitForFunction(
      () => document.getElementById("btnScenario").disabled === false,
      { timeout: 15000 }
    );
    const alertCount = parseInt(await page.textContent("#statAlerts"), 10);
    ok("au moins une alerte détectée pendant le scénario", alertCount > 0, `alertCount=${alertCount}`);

    const rows = await page.$$eval("#portLogBody tr", (trs) => trs.length);
    ok("le registre d'IDs/ports live est rempli", rows > 0, `rows=${rows}`);

    const firstRowPort = await page.$eval("#portLogBody tr:first-child td:nth-child(4)", (el) => el.textContent.trim());
    ok("chaque alerte a un port cible probable non vide", firstRowPort.length > 0, firstRowPort);

    ok("aucune erreur JS pendant le scénario", jsErrors.length === 0, jsErrors.join("; "));
  });

  // ---- 3. CSV export produces valid, parseable content ----
  section("3. Export CSV du registre live");
  await withPage(browser, async (page) => {
    await page.goto(`file://${PLATFORM_PATH}`, { waitUntil: "load", timeout: 30000 });
    await page.waitForSelector("#loadingOverlay", { state: "hidden", timeout: 25000 });
    await page.click("#btnScenario");
    await page.waitForFunction(
      () => document.getElementById("btnScenario").disabled === false,
      { timeout: 15000 }
    );
    const [download] = await Promise.all([
      page.waitForEvent("download"),
      page.click("#btnExportPortLog"),
    ]);
    const csvPath = await download.path();
    const csv = fs.readFileSync(csvPath, "utf8");
    const lines = csv.trim().split("\n");
    ok("le CSV a un en-tête + au moins une ligne de données", lines.length >= 2, `lines=${lines.length}`);
    ok("l'en-tête contient les colonnes attendues",
      lines[0] === "id,type_attaque,ports_contactes,ports_cible_probable,confiance_pct,verite_terrain",
      lines[0]);
  });

  // ---- 4. Corrupted / edge-case uploads never crash the page ----
  section("4. Robustesse — fichiers corrompus (onglet données réelles)");
  const edgeFiles = ["empty.txt", "garbage.txt", "malformed.txt", "tiny.txt"];
  for (const fname of edgeFiles) {
    await withPage(browser, async (page, jsErrors) => {
      await page.goto(`file://${PLATFORM_PATH}`, { waitUntil: "load", timeout: 30000 });
      await page.waitForSelector("#loadingOverlay", { state: "hidden", timeout: 25000 });
      await page.click('.tab-btn[data-tab="tabUpload"]');
      const fileInput = await page.$("#csvFile");
      await fileInput.setInputFiles(path.join(TMP_DIR, fname));
      await new Promise((r) => setTimeout(r, 2500));
      ok(`${fname} : pas de crash JS`, jsErrors.length === 0, jsErrors.join("; "));
      const status = await page.textContent("#uploadStatus").catch(() => "");
      ok(`${fname} : un message de statut est affiché`, status.trim().length > 0);
    });
  }

  // ---- 5. Real NSL-KDD data upload: end-to-end + genuine service->port registry ----
  section("5. Upload de données NSL-KDD réelles");
  if (!realSampleExists) {
    console.log("  (ignoré : KDDTrain+.txt introuvable à côté du projet)");
  } else {
    await withPage(browser, async (page, jsErrors) => {
      await page.goto(`file://${PLATFORM_PATH}`, { waitUntil: "load", timeout: 30000 });
      await page.waitForSelector("#loadingOverlay", { state: "hidden", timeout: 25000 });
      await page.click('.tab-btn[data-tab="tabUpload"]');
      const fileInput = await page.$("#csvFile");
      await fileInput.setInputFiles(realSample);
      await page.waitForFunction(
        () => document.getElementById("uploadStatus")?.textContent.includes("Terminé"),
        { timeout: 20000 }
      );
      ok("aucune erreur JS pendant l'entraînement sur données réelles", jsErrors.length === 0, jsErrors.join("; "));

      const precision = parseFloat(await page.textContent("#realPrecision").catch(() => "NaN"));
      ok("precision (réel) est un nombre entre 0 et 1", precision >= 0 && precision <= 1, `precision=${precision}`);

      const regRows = await page.$$eval("#realPortLogBody tr", (trs) => trs.length);
      ok("le registre de ports réels (NSL-KDD) est rempli", regRows > 0, `rows=${regRows}`);

      const firstProto = await page.$eval("#realPortLogBody tr:first-child td:nth-child(5)", (el) => el.textContent.trim()).catch(() => "");
      ok("chaque ligne a un protocole renseigné (tcp/udp/icmp/?)", firstProto.length > 0, firstProto);

      const [download] = await Promise.all([
        page.waitForEvent("download"),
        page.click("#btnExportRealPortLog"),
      ]);
      const csv = fs.readFileSync(await download.path(), "utf8");
      ok("l'export CSV des ports réels est non vide", csv.trim().split("\n").length >= 2);
    });
  }

  // ---- 6. SERVICE_PORT map completeness vs the official NSL-KDD service list ----
  section("6. Couverture du mapping service -> port (SERVICE_PORT)");
  await withPage(browser, async (page) => {
    await page.goto(`file://${PLATFORM_PATH}`, { waitUntil: "load", timeout: 30000 });
    await page.waitForSelector("#loadingOverlay", { state: "hidden", timeout: 25000 });
    const missing = await page.evaluate((officialList) => {
      // eslint-disable-next-line no-undef
      return officialList.filter((s) => !(s in SERVICE_PORT));
    }, OFFICIAL_SERVICES);
    ok(`les ${OFFICIAL_SERVICES.length} services officiels NSL-KDD sont tous couverts`,
      missing.length === 0, `manquants: ${missing.join(", ")}`);
  });

  await browser.close();
  fs.rmSync(TMP_DIR, { recursive: true, force: true });

  console.log(`\n${"=".repeat(50)}\n${pass} tests réussis, ${fail} échoués\n${"=".repeat(50)}`);
  process.exit(fail === 0 ? 0 : 1);
}

main().catch((err) => {
  console.error("ERREUR FATALE DANS LA SUITE DE TESTS:", err);
  process.exit(1);
});
