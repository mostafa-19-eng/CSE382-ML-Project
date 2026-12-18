// From the worktree root, set HOTELIQ_PLAYWRIGHT to an installed playwright-core directory.
// Optional HOTELIQ_CHROMIUM selects a local Chromium executable.
const assert = require("node:assert/strict");
const { spawn, execFileSync } = require("node:child_process");
const { existsSync, mkdirSync, writeFileSync } = require("node:fs");
const { join } = require("node:path");
const { chromium } = require(process.env.HOTELIQ_PLAYWRIGHT || "playwright-core");

const port = Number(process.env.HOTELIQ_BROWSER_PORT || "8501");
assert.ok(Number.isInteger(port) && port > 0 && port <= 65535, "Invalid HOTELIQ_BROWSER_PORT");
const url = "http://127.0.0.1:" + port;
const output = process.argv[2] || ".cache/p6/browser";
const viewportSizes = {
  desktop: { width: 1440, height: 900 },
  laptop: { width: 1280, height: 800 },
  tablet: { width: 768, height: 1024 },
  mobile: { width: 390, height: 844 },
};
const headings = ["HotelIQ", "Live Prediction", "Dataset & EDA", "Regression",
  "Classification", "Clustering", "PCA & LDA", "Model Comparison", "Hyperparameters", "System Status"];
const hasPlot = new Set(["Dataset & EDA", "Classification", "Clustering", "PCA & LDA", "Model Comparison", "Hyperparameters"]);
const main = (page) => page.getByTestId("stMain");
const sidebar = (page) => page.getByTestId("stSidebar");
const heading = (page, name) => main(page).getByRole("heading", { name, level: 1, exact: true });
const button = (page, name) => main(page).getByText(name, { exact: true });
const elapsed = (start) => Math.round(performance.now() - start);
const pause = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const local = (uri) => ["127.0.0.1", "localhost", "[::1]"].includes(new URL(uri).hostname);
const slug = (name) => name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/-$/, "");
const measured = {};
const errors = [];
const blocked = new Set();
const serverLog = [];
const guard = String.raw`
import ipaddress
import sys
import socket

def loopback(host):
    if host is None or host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False

def local_only(event, args):
    host = None
    if event in ("socket.connect", "socket.sendto") and isinstance(args[1], tuple):
        host = args[1][0]
    if event in ("socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr"):
        host = args[0]
    if not loopback(host):
        print("P6 denied", host, file=sys.stderr, flush=True)
        raise OSError("P6 process can only access loopback")

sys.addaudithook(local_only)
try:
    socket.getaddrinfo("example.invalid", 443)
except OSError:
    print("P6 offline self-check passed", flush=True)
else:
    raise AssertionError("Offline restriction should block external lookup")

from streamlit.web.cli import main
port = sys.argv[1]
sys.argv = ["streamlit", "run", "app.py", "--server.port", port]
main()
`;



async function captureInfoAlert(page) {
  await select(page, "search_model", /XGBoost/);
  const message = main(page).getByText(/The archived run reports grouped CV/);
  await message.waitFor();
  measured.infoAlert = await message.evaluate((node) => {
    const ancestor = node.closest('[data-testid="stAlert"]');
    const backgrounds = [];
    for (let element = node; element && element !== ancestor?.parentElement; element = element.parentElement) {
      backgrounds.push([element.dataset.testid || element.dataset.baseweb, getComputedStyle(element).backgroundColor]);
    }
    return { foreground: getComputedStyle(node).color, backgrounds };
  });
  await page.screenshot({ path: join(output, "desktop-xgb-information.png") });
}

async function captureWindowsCv(page) {
  await main(page).getByText("Classification", { exact: true }).click();
  await main(page).getByText("Test · Decision Tree and MLP", { exact: true }).waitFor();
  await main(page).getByRole("combobox").first().click();
  await page.getByRole("option").filter({ hasText: /Historical training CV.*Logistic Regression/ }).click();
  await page.getByTestId("stStatusWidget").waitFor({ state: "hidden" });
  const missing = main(page).getByText("Results unavailable for this protocol.", { exact: true });
  const chart = main(page).getByText("Logistic Regression · Baseline", { exact: true });
  await missing.or(chart).first().waitFor();
  measured.logisticCvRendered = await chart.isVisible();
  await page.screenshot({ path: join(output, "desktop-logistic-training-cv.png") });
}

async function waitForSidebar(page) {
  await page.evaluate(async () => {
    await new Promise(requestAnimationFrame);
    await new Promise(requestAnimationFrame);
    const sidebar = document.querySelector('[data-testid="stSidebar"]');
    await Promise.allSettled(sidebar.getAnimations().map((animation) => animation.finished));
  });
}

async function openSidebar(page) {
  const expand = page.getByTestId("stExpandSidebarButton");
  if (await expand.isVisible()) {
    await expand.click(); await waitForSidebar(page);
    await sidebar(page).getByText("Home", { exact: true }).waitFor();
  }
}

async function closeSidebar(page, width) {
  if (width > 900) return;
  const collapse = sidebar(page).getByTestId("stSidebarCollapseButton").locator("button");
  if (await collapse.isVisible()) { await collapse.click(); await waitForSidebar(page); }
}

async function settled(page, name) {
  await heading(page, name).waitFor();
  await page.getByTestId("stStatusWidget").waitFor({ state: "hidden" });
  if (hasPlot.has(name)) await main(page).locator(".js-plotly-plot .main-svg").first().waitFor();
  if (name === "Live Prediction") await button(page, "Analyze Booking").waitFor();
  if (name === "System Status") await main(page).getByText("Deduplicated bookings · Available", { exact: true }).waitFor();
  assert.equal(await page.getByTestId("stException").count(), 0, await main(page).innerText());
  await main(page).evaluate((node) => { node.scrollTop = 0; });
}

async function navigate(page, name, width) {
  const start = performance.now();
  await openSidebar(page);
  await sidebar(page).getByText(name === "HotelIQ" ? "Home" : name, { exact: true }).click();
  await closeSidebar(page, width);
  await settled(page, name);
  return elapsed(start);
}

async function inspect(page) {
  return main(page).evaluate((root) => {
    const visible = (element) => element.getBoundingClientRect().width > 0;
    const wrap = root.querySelector(".stMainBlockContainer");
    const overflow = (node) => node.scrollWidth - node.clientWidth;
    const rect = root.getBoundingClientRect();
    const mui = (selector) => [...root.querySelectorAll(selector)].filter(visible);
    const overflowing = mui("button, [role=combobox], [data-testid=stDataFrame], [data-testid=stImage], [data-testid=stPlotlyChart]")
      .filter((node) => { const r = node.getBoundingClientRect(); return r.right > rect.right + 3 || r.left < rect.left - 3; })
      .map((node) => node.getAttribute("data-testid") || node.textContent.trim().slice(0, 45));
    const truncatedMetrics = mui("[data-testid=stMetricValue], [data-testid=stMetricLabel]")
      .filter((node) => overflow(node) > 3 || [...node.children].some((child) => overflow(child) > 3))
      .map((node) => node.textContent.trim());
    const inaccessible = mui("input:not([type=hidden]), [role=combobox]")
      .filter((node) => !node.labels?.length && !node.getAttribute("aria-label") && !node.getAttribute("aria-labelledby"))
      .map((node) => node.outerHTML.slice(0, 100));
    return { overflow: Math.max(overflow(root), overflow(wrap), document.documentElement.scrollWidth - innerWidth),
      overflowing, truncatedMetrics, inaccessible,
      plots: mui(".js-plotly-plot .main-svg").filter((node) => node.parentNode.clientWidth > 0).length,
      tables: mui("[data-testid=stDataFrame] canvas").length,
      images: mui("img").length };
  });
}

async function select(page, key, label) {
  await page.locator(".st-key-" + key).getByRole("combobox").click();
  await page.getByRole("option").filter({ hasText: label }).first().click();
  await page.getByTestId("stStatusWidget").waitFor({ state: "hidden" });
}

async function analyze(page, expected) {
  const result = main(page).getByRole("heading", { name: "Booking results", exact: true });
  const start = performance.now();
  if (await result.isVisible()) {
    const before = await page.locator(".prediction").allTextContents();
    await button(page, "Analyze Booking").click();
    await page.getByTestId("stStatusWidget").waitFor({ state: "hidden" });
    assert.deepEqual(await page.locator(".prediction").allTextContents(), before);
  } else {
    await button(page, "Analyze Booking").click();
    await result.waitFor();
  }
  await page.locator(".prediction").nth(2).waitFor();
  if (expected) assert.match(await page.locator(".prediction.clustering").innerText(), expected);
  return elapsed(start);
}

async function bookingFlows(page, browser, width) {
  const result = main(page).getByRole("heading", { name: "Booking results", exact: true });
  for (const [name, target] of [
    ["Data Analysis", "Dataset & EDA"], ["Price Prediction", "Live Prediction"],
    ["Cancellation Prediction", "Live Prediction"], ["Customer Segmentation", "Live Prediction"],
  ]) {
    await navigate(page, "HotelIQ", width);
    await button(page, name).click();
    await settled(page, target);
    if (target === "Live Prediction") {
      await main(page).getByText(/Shortcut focus/).waitFor();
      assert.equal(await result.count(), 0);
    }
  }
  await button(page, "Load Example Booking").click();
  await main(page).getByText(/Row 8107/).waitFor();
  assert.equal(await result.count(), 0);
  const extra = main(page).getByText("Additional Booking Details", { exact: true });
  if (!(await page.locator(".st-key-field_PreviousBookingsNotCanceled input").isVisible())) await extra.click();
  await page.locator(".st-key-field_PreviousBookingsNotCanceled").locator("input").waitFor();
  measured.browserFirstPredictionMs = await analyze(page, /Cluster \d+/);
  const defaultCards = await page.locator(".prediction").allTextContents();
  await result.scrollIntoViewIfNeeded();
  await page.screenshot({ path: join(output, "desktop-live-results.png") });
  await navigate(page, "Regression", width);
  await navigate(page, "Live Prediction", width);
  assert.deepEqual(await page.locator(".prediction").allTextContents(), defaultCards);

  await select(page, "pick_regression", /Random Forest/);
  await select(page, "pick_classification", /Decision Tree/);
  await select(page, "pick_clustering", /DBSCAN/);
  await result.waitFor({ state: "hidden" });
  await analyze(page, /Analysis only/);
  await select(page, "pick_regression", /XGBoost/);
  await select(page, "pick_classification", /MLP/);
  await select(page, "pick_clustering", /Agglomerative/);
  await result.waitFor({ state: "hidden" });
  await analyze(page, /Analysis only/);

  await button(page, "Reset Form").click();
  const clusterControl = page.locator(".st-key-pick_clustering");
  await result.waitFor({ state: "hidden" });
  await clusterControl.scrollIntoViewIfNeeded();
  if (process.env.HOTELIQ_EXPECT_RESET_DEFECT === "1") {
    await page.waitForFunction(() => document.querySelector(".st-key-field_ADR input")?.value === "");
    assert.match(await clusterControl.innerText(), /Agglomerative/);
    await page.screenshot({ path: join(output, "desktop-model-reset.png") });
    return;
  }
  await clusterControl.getByText(/Optimized K-Means/).waitFor();
  await page.screenshot({ path: join(output, "desktop-model-reset.png") });
  await page.waitForFunction(() => document.querySelector(".st-key-field_ADR input")?.value === "");
  await result.waitFor({ state: "hidden" });
  await button(page, "Load Example Booking").click();
  await main(page).getByText(/Row 8107/).waitFor();
  await main(page).getByText("Compare Models", { exact: true }).click();
  await page.locator(".st-key-pick_more_regression").waitFor();
  measured.browserAllComparisonsMs = await analyze(page, /Cluster \d+/);
  const comparison = main(page).getByRole("heading", { name: "Same-booking comparison" });
  await comparison.waitFor();
  assert.equal(await page.locator(".compare.regression > div").count(), 5);
  assert.equal(await page.locator(".compare.classification > div").count(), 3);
  await comparison.scrollIntoViewIfNeeded();
  await page.screenshot({ path: join(output, "desktop-live-comparisons.png") });

  const adr = page.locator(".st-key-field_ADR").locator("input");
  await adr.fill("");
  await adr.press("Enter");
  await result.waitFor({ state: "hidden" });
  await analyze(page, /Cluster \d+/);
  assert.match(await page.locator(".prediction.classification").innerText(), /Enter the known booked ADR/);
  assert.match(await page.locator(".prediction.regression").innerText(), /\d+\.\d+ ADR/);

  const second = await makeContext(browser, viewportSizes.desktop);
  try {
    const independent = await second.newPage();
    await independent.goto(url);
    await settled(independent, "HotelIQ");
    await navigate(independent, "Live Prediction", viewportSizes.desktop.width);
    assert.equal(await independent.locator(".prediction").count(), 0);
    assert.equal(await independent.locator(".st-key-field_ADR").locator("input").inputValue(), "");
    await button(independent, "Load Example Booking").click();
    await independent.locator(".st-key-field_ADR").locator("input").waitFor();
    await analyze(independent, /Cluster \d+/);
    assert.match(await page.locator(".prediction.classification").innerText(), /Enter the known booked ADR/);
  } finally {
    await second.close();
  }
  await button(page, "Reset Form").click();
  await page.locator(".st-key-pick_clustering").getByText(/Optimized K-Means/).waitFor();
  await page.waitForFunction(() => document.querySelector(".st-key-field_ADR input")?.value === "");
  await result.waitFor({ state: "hidden" });
}

async function makeContext(browser, viewport) {
  const context = await browser.newContext({ viewport, serviceWorkers: "block" });
  await context.route("**/*", (route) => {
    if (local(route.request().url())) return route.continue();
    blocked.add(route.request().url());
    return route.abort();
  });
  await context.routeWebSocket("**/*", (route) => {
    if (local(route.url())) return route.connectToServer();
    blocked.add(route.url());
    return route.close();
  });
  context.on("page", (page) => page.on("pageerror", (error) => errors.push(error.message)));
  return context;
}

async function verifyHealth(server) {
  for (let i = 0; i < 160; i++) {
    if (server.exitCode !== null) throw new Error(serverLog.join(""));
    try {
      const response = await fetch(url + "/_stcore/health");
      if (response.ok && await response.text() === "ok" && serverLog.join("").includes("URL: " + url)) return;
    } catch { /* TCP socket not available yet. */ }
    await pause(100);
  }
  throw new Error("Streamlit health did not become ready");
}

function memory(server) {
  if (process.platform !== "win32") return undefined;
  const command = "Get-CimInstance Win32_Process -Filter 'ParentProcessId=" + server.pid +
    "' | ForEach-Object { Get-Process -Id $_.ProcessId } | Select-Object Id,WorkingSet64,PeakWorkingSet64 | ConvertTo-Json -Compress";
  const result = execFileSync("powershell.exe", ["-NoProfile", "-Command", command], { encoding: "utf8" }).trim();
  return result ? JSON.parse(result) : undefined;
}

async function run() {
  mkdirSync(output, { recursive: true });
  const python = process.env.HOTELIQ_PYTHON || (process.platform === "win32"
    ? join(".venv-demo", "Scripts", "python.exe") : ".venv-demo/bin/python");
  if (process.platform === "win32") assert.ok(existsSync(python), python);
  const chrome = process.env.HOTELIQ_CHROMIUM || (process.platform === "win32"
    ? "C:/Program Files/Google/Chrome/Application/chrome.exe" : undefined);
  const started = performance.now();
  const server = spawn(python, ["-u", "-c", guard, String(port)], {
    env: { ...process.env, OMP_NUM_THREADS: "2", OPENBLAS_NUM_THREADS: "2",
      MPLCONFIGDIR: join(process.cwd(), ".cache", "mpl"), PYTHONDONTWRITEBYTECODE: "1" },
    windowsHide: true,
    stdio: ["ignore", "pipe", "pipe"],
  });
  server.on("error", (error) => serverLog.push(error.message));
  server.stdout.on("data", (data) => serverLog.push(data.toString()));
  server.stderr.on("data", (data) => serverLog.push(data.toString()));
  let browser;
  try {
    await verifyHealth(server);
    measured.freshHealthMs = elapsed(started);
    measured.port = port;
    assert.match(serverLog.join(""), /P6 offline self-check passed/);
    browser = await chromium.launch({
      executablePath: chrome,
      headless: true,
      args: ["--disable-background-networking", "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1, EXCLUDE localhost"],
    });
    measured.browser = browser.version();
    const audit = {};
    measured.viewports = audit;
    for (const [device, viewport] of Object.entries(viewportSizes)) {
      audit[device] = {};
      const context = await makeContext(browser, viewport);
      try {
        const page = await context.newPage();
        const start = performance.now();
        await page.goto(url);
        await settled(page, "HotelIQ");
        if (device === "desktop") {
          measured.firstHomeMs = elapsed(start); measured.sidebarAccessibility = await sidebar(page).ariaSnapshot();
          await page.keyboard.press("Tab");
          assert.equal(await page.evaluate(() => document.activeElement.tagName), "BUTTON");
          const datasetStart = performance.now(); await sidebar(page).getByRole("button", { name: /Dataset & EDA/ }).focus();
          await page.keyboard.press("Enter");
          await settled(page, "Dataset & EDA"); measured.firstDatasetMs = elapsed(datasetStart);
          await navigate(page, "HotelIQ", viewport.width);
          await assert.rejects(page.evaluate(() => fetch("https://example.invalid/p6-probe")));
          assert.ok(blocked.delete("https://example.invalid/p6-probe"));
        }
        for (const name of headings) {
          console.log(device, name);
          const milliseconds = name === "HotelIQ" ? 0 : await navigate(page, name, viewport.width);
          audit[device][name] = { milliseconds, ...await inspect(page) };
          await page.screenshot({ path: join(output, device + "-" + slug(name) + ".png") });
          if (device === "desktop" && name === "Model Comparison") await captureWindowsCv(page);
          if (device === "desktop" && name === "Hyperparameters") await captureInfoAlert(page);
          if (device === "laptop" && name === "Classification") {
            await main(page).getByText("Five-fold cross-validation and tuning", { exact: true }).click();
            const searchName = main(page).getByText("RandomizedSearchCV", { exact: true });
            await searchName.evaluate((node) => node.scrollIntoView({ block: "center" }));
            const card = searchName.locator('xpath=ancestor::*[@data-testid="stMetric"]'); await card.screenshot({ path: join(output, "laptop-classification-tuning.png"), animations: "disabled" });
          }
          if (name === "System Status" && process.env.HOTELIQ_LAYOUT_ONLY !== "1") {
            await main(page).getByText("Ready", { exact: true }).nth(10).waitFor();
            assert.equal(await main(page).getByText("Ready", { exact: true }).count(), 11);
          }
          if (device === "desktop" && name === "Live Prediction" && process.env.HOTELIQ_LAYOUT_ONLY !== "1") {
            await bookingFlows(page, browser, viewport.width);
          }
          if (device === "mobile" && name === "Live Prediction" && process.env.HOTELIQ_LAYOUT_ONLY !== "1") {
            await button(page, "Load Example Booking").click();
            await main(page).getByText(/Row 8107/).waitFor();
            await analyze(page, /Cluster \d+/);
            await page.locator(".prediction").first().evaluate((node) => node.scrollIntoView({ block: "start" }));
            await page.screenshot({ path: join(output, "mobile-live-results.png") });
          }
        }
      } finally {
        await context.close();
      }
    }
    measured.memory = memory(server);
    assert.equal(errors.length, 0, errors.join("\n"));
    assert.equal(serverLog.join("").match(/P6 denied /g)?.length, 1, serverLog.join(""));
    if (process.env.HOTELIQ_LAYOUT_ONLY !== "1") {
      assert.ok(measured.logisticCvRendered, "Archived Logistic Regression training CV did not render");
      assert.equal(Object.values(audit).flatMap(Object.values).filter((v) => v.overflow > 3 || v.overflowing.length || v.truncatedMetrics.length || v.inaccessible.length).length, 0, JSON.stringify(audit));
    }
    measured.passed = true;
  } finally {
    measured.blocked = [...blocked];
    measured.pageErrors = errors;
    writeFileSync(join(output, "browser.json"), JSON.stringify(measured, null, 2));
    writeFileSync(join(output, "server.log"), serverLog.join(""));
    if (browser) await browser.close();
    // On Windows venv's launcher owns a separate Python process.
    if (server.pid && server.exitCode === null && process.platform === "win32") {
      execFileSync("taskkill.exe", ["/PID", String(server.pid), "/T", "/F"], { windowsHide: true });
    } else if (server.exitCode === null) {
      server.kill();
    }
  }
}

run().catch((error) => { console.error(error); process.exitCode = 1; });
