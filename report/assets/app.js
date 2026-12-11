/* Static scientific report renderer (vanilla JS + vendored Chart.js, zero network calls) */
(function () {
  "use strict";

  const THEME_KEY = "vtb-theme";
  const charts = [];

  function readCssVar(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function applyTheme(theme) {
    if (theme === "light" || theme === "dark") {
      document.documentElement.setAttribute("data-theme", theme);
    } else {
      document.documentElement.removeAttribute("data-theme");
    }
    const btn = document.getElementById("theme-toggle");
    if (btn) {
      const effective =
        document.documentElement.getAttribute("data-theme") ||
        (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
      btn.textContent = effective === "dark" ? "Switch to light mode" : "Switch to dark mode";
      btn.setAttribute("aria-pressed", String(effective === "dark"));
    }
  }

  function initThemeToggle() {
    let saved = null;
    try {
      saved = window.localStorage.getItem(THEME_KEY);
    } catch (_err) {
      saved = null;
    }
    applyTheme(saved);

    const btn = document.getElementById("theme-toggle");
    if (btn) {
      btn.addEventListener("click", function () {
        const current =
          document.documentElement.getAttribute("data-theme") ||
          (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
        const next = current === "dark" ? "light" : "dark";
        try {
          window.localStorage.setItem(THEME_KEY, next);
        } catch (_err) {
          /* ignore storage restrictions */
        }
        applyTheme(next);
        if (window.__vtbData) {
          renderAllCharts(window.__vtbData);
        }
      });
    }
  }

  function fmt(val, digits) {
    if (val === null || val === undefined || Number.isNaN(Number(val))) {
      return "—";
    }
    return Number(val).toFixed(digits === undefined ? 3 : digits);
  }

  function escapeHtml(text) {
    const div = document.createElement("div");
    div.textContent = text == null ? "" : String(text);
    return div.innerHTML;
  }

  function predictorColor(row) {
    if (row.predictor_kind === "cellgemma") {
      return readCssVar("--model");
    }
    if (row.predictor === "mean_other_vaccines") {
      return readCssVar("--observed");
    }
    return readCssVar("--baseline");
  }

  function destroyCharts() {
    while (charts.length > 0) {
      const ch = charts.pop();
      if (ch && typeof ch.destroy === "function") {
        ch.destroy();
      }
    }
  }

  function renderSummaryTable(data) {
    const tbody = document.getElementById("summary-tbody");
    const metricCols = ["spearman_mean", "pearson_mean"].concat(
      (data.top_k_values || [50, 100, 200]).map((k) => `top_${k}_enrichment_mean`)
    );

    const bestByCol = {};
    for (const col of metricCols) {
      const vals = data.summary_table.map((r) => Number(r[col]));
      bestByCol[col] = Math.max.apply(null, vals);
    }

    tbody.innerHTML = data.summary_table
      .map((row) => {
        const cells = metricCols
          .map((col) => {
            const v = Number(row[col]);
            const isBest = Math.abs(v - bestByCol[col]) < 1e-12;
            return `<td class="num">${fmt(v, 3)}${isBest ? '<span class="best-tag">[best]</span>' : ""}</td>`;
          })
          .join("");
        return `<tr>
          <td><strong>${escapeHtml(row.predictor)}</strong><div class="small">${escapeHtml(row.proxy_tier)} | ctx: ${escapeHtml(row.baseline_context)} | quant: ${escapeHtml(row.quantization)}</div></td>
          <td class="num">${escapeHtml(row.n_vaccines_evaluated)}</td>
          ${cells}
        </tr>`;
      })
      .join("");
  }

  function renderSmallMultiples(data, metricKey) {
    const grid = document.getElementById("multiples-grid");
    const tableBody = document.getElementById("per-vaccine-tbody");
    const vaccines = data.vaccines || [];
    const textColor = readCssVar("--text");
    const gridColor = readCssVar("--border");

    grid.innerHTML = vaccines
      .map(
        (vac, idx) => `<div class="mini-chart-card">
          <h3>${escapeHtml(vac)}</h3>
          <div class="mini-chart-box"><canvas id="mini-chart-${idx}" aria-label="Per-predictor ${escapeHtml(metricKey)} for ${escapeHtml(vac)}"></canvas></div>
        </div>`
      )
      .join("");

    const tableRows = [];
    vaccines.forEach((vac, idx) => {
      const rows = (data.per_vaccine || []).filter((r) => r.vaccine_id === vac);
      rows.forEach((r) => tableRows.push(r));

      const canvas = document.getElementById(`mini-chart-${idx}`);
      if (!canvas || typeof window.Chart === "undefined") {
        return;
      }
      const labels = rows.map((r) => r.predictor);
      const values = rows.map((r) => Number(r[metricKey] || 0));
      const colors = rows.map((r) => predictorColor(r));

      const ch = new window.Chart(canvas.getContext("2d"), {
        type: "bar",
        data: {
          labels,
          datasets: [
            {
              label: metricKey,
              data: values,
              backgroundColor: colors,
              borderColor: colors,
              borderWidth: 1,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          indexAxis: "y",
          plugins: {
            legend: { display: false },
            tooltip: {
              callbacks: {
                afterLabel: function (ctx) {
                  const r = rows[ctx.dataIndex];
                  const lo = r[`${metricKey}_ci_lo`];
                  const hi = r[`${metricKey}_ci_hi`];
                  if (lo !== undefined && hi !== undefined) {
                    return `95% CI: [${fmt(lo, 3)}, ${fmt(hi, 3)}]`;
                  }
                  return "";
                },
              },
            },
          },
          scales: {
            x: {
              ticks: { color: textColor },
              grid: { color: gridColor },
            },
            y: {
              ticks: { color: textColor, font: { size: 11 } },
              grid: { display: false },
            },
          },
        },
      });
      charts.push(ch);
    });

    tableBody.innerHTML = tableRows
      .map((r) => {
        const ciLo = r[`${metricKey}_ci_lo`];
        const ciHi = r[`${metricKey}_ci_hi`];
        const ciStr =
          ciLo !== undefined && ciHi !== undefined ? `[${fmt(ciLo, 3)}, ${fmt(ciHi, 3)}]` : "—";
        const spread =
          r.n_cg_samples !== undefined
            ? `n=${r.n_cg_samples}, std=${fmt(r.sample_spearman_std, 3)}`
            : "—";
        return `<tr>
          <td>${escapeHtml(r.vaccine_id)}</td>
          <td>${escapeHtml(r.predictor)}</td>
          <td class="num">${escapeHtml(r.n_subjects)}</td>
          <td class="num">${fmt(r[metricKey], 3)}</td>
          <td class="num">${escapeHtml(ciStr)}</td>
          <td class="num">${escapeHtml(spread)}</td>
        </tr>`;
      })
      .join("");
  }

  function renderDetailView(data) {
    const vacSel = document.getElementById("detail-vaccine");
    const predSel = document.getElementById("detail-predictor");
    const vac = vacSel.value;
    const vacDetails = (data.details && data.details[vac]) || {};
    const predKeys = Object.keys(vacDetails);

    if (predKeys.length === 0) {
      return;
    }
    if (!predKeys.includes(predSel.value)) {
      predSel.innerHTML = predKeys
        .map((k) => `<option value="${escapeHtml(k)}">${escapeHtml(k)}</option>`)
        .join("");
    }
    const detail = vacDetails[predSel.value] || vacDetails[predKeys[0]];
    if (!detail) {
      return;
    }

    const canvas = document.getElementById("scatter-chart");
    const textColor = readCssVar("--text");
    const gridColor = readCssVar("--border");
    const ptColor = readCssVar("--observed");

    if (canvas && typeof window.Chart !== "undefined") {
      const pts = (detail.scatter_points || []).map((p) => ({
        x: p.obs,
        y: p.pred,
        gene: p.gene,
      }));
      const ch = new window.Chart(canvas.getContext("2d"), {
        type: "scatter",
        data: {
          datasets: [
            {
              label: `${vac}: ${predSel.value}`,
              data: pts,
              backgroundColor: ptColor,
              borderColor: ptColor,
              pointStyle: "circle",
              pointRadius: 4,
            },
          ],
        },
        options: {
          responsive: true,
          maintainAspectRatio: false,
          plugins: {
            legend: { labels: { color: textColor } },
            tooltip: {
              callbacks: {
                label: function (ctx) {
                  const p = ctx.raw;
                  return `${p.gene}: obs=${fmt(p.x, 3)}, pred=${fmt(p.y, 3)}`;
                },
              },
            },
          },
          scales: {
            x: {
              title: { display: true, text: "Observed day-1 log2 fold change", color: textColor },
              ticks: { color: textColor },
              grid: { color: gridColor },
            },
            y: {
              title: { display: true, text: "Predicted score", color: textColor },
              ticks: { color: textColor },
              grid: { color: gridColor },
            },
          },
        },
      });
      charts.push(ch);
    }

    const obsUpSet = new Set(detail.obs_top_up || []);
    const obsDnSet = new Set(detail.obs_top_down || []);
    document.getElementById("detail-up-genes").innerHTML = (detail.pred_top_up || [])
      .map(
        (g) =>
          `<span class="gene-pill ${obsUpSet.has(g) ? "match" : ""}">${escapeHtml(g)}</span>`
      )
      .join("") || '<span class="small">None predicted up</span>';
    document.getElementById("detail-down-genes").innerHTML = (detail.pred_top_down || [])
      .map(
        (g) =>
          `<span class="gene-pill ${obsDnSet.has(g) ? "match" : ""}">${escapeHtml(g)}</span>`
      )
      .join("") || '<span class="small">None predicted down</span>';
    document.getElementById("detail-obs-up-genes").innerHTML = (detail.obs_top_up || [])
      .map((g) => `<span class="gene-pill">${escapeHtml(g)}</span>`)
      .join("");
    document.getElementById("detail-obs-down-genes").innerHTML = (detail.obs_top_down || [])
      .map((g) => `<span class="gene-pill">${escapeHtml(g)}</span>`)
      .join("");
  }

  function renderMappings(data) {
    const mappings = data.proxy_mappings || {};
    const uniform = mappings.uniform_primary || {};
    const uniformBox = document.getElementById("uniform-mapping-note");
    uniformBox.innerHTML = `<strong>Tier 1 (Primary, uniform):</strong> <span class="mono">${escapeHtml(
      uniform.id || ""
    )}</span> — cytokines: <span class="mono">${escapeHtml(
      (uniform.cytokines || []).join(", ")
    )}</span>. ${escapeHtml(uniform.rationale || "")}`;

    const tbody = document.getElementById("mappings-tbody");
    const vacs = mappings.vaccines || {};
    const rows = [];
    Object.keys(vacs).forEach((vacId) => {
      const v = vacs[vacId];
      (v.proxies || [])
        .filter((p) => !p.is_example)
        .forEach((p) => {
          rows.push(`<tr>
            <td><strong>${escapeHtml(vacId)}</strong><div class="small">${escapeHtml(v.vaccine_type)} (${escapeHtml(v.pathogen)})</div></td>
            <td class="mono">${escapeHtml(p.tier)}</td>
            <td class="mono">${escapeHtml((p.cytokines || []).join(", "))}</td>
            <td>${escapeHtml(p.rationale)}</td>
          </tr>`);
        });
    });
    tbody.innerHTML = rows.join("");
  }

  function renderMethodsAndLimitations(data) {
    document.getElementById("meta-summary").textContent =
      `Shared gene universe: ${data.n_genes_universe} uppercase HGNC protein-coding genes across ${
        (data.cohort_summary || []).length
      } GEO cohorts (${data.n_vaccines} vaccine conditions). Bootstrap: ${
        data.bootstrap_resamples
      } subject resamples (${Math.round((data.bootstrap_ci || 0.95) * 100)}% CI).`;

    const cBody = document.getElementById("cohorts-tbody");
    cBody.innerHTML = (data.cohort_summary || [])
      .map(
        (c) => `<tr>
          <td class="mono">${escapeHtml(c.cohort_id)}</td>
          <td class="mono">${escapeHtml(c.gse)}</td>
          <td>${escapeHtml(c.vaccine_id)}</td>
          <td>${escapeHtml(c.platform_class)} / ${escapeHtml(c.tissue)}</td>
          <td class="num">${escapeHtml(c.n_paired_subjects)}</td>
          <td class="num">${escapeHtml(c.n_genes_cohort)}</td>
        </tr>`
      )
      .join("");

    const limList = document.getElementById("limitations-list");
    limList.innerHTML = (data.known_limitations || [])
      .map((item) => `<li>${escapeHtml(item)}</li>`)
      .join("");
  }

  function renderAllCharts(data) {
    destroyCharts();
    const metricKey = document.getElementById("multiples-metric").value;
    renderSmallMultiples(data, metricKey);
    renderDetailView(data);
  }

  function initCopyButtons() {
    document.querySelectorAll("[data-copy-target]").forEach((btn) => {
      btn.addEventListener("click", function () {
        const target = document.getElementById(btn.getAttribute("data-copy-target"));
        if (!target) {
          return;
        }
        const text = target.textContent || "";
        if (navigator.clipboard && navigator.clipboard.writeText) {
          navigator.clipboard.writeText(text).then(() => {
            const orig = btn.textContent;
            btn.textContent = "Copied";
            setTimeout(() => {
              btn.textContent = orig;
            }, 1500);
          });
        }
      });
    });
  }

  function bootstrapReport(data) {
    window.__vtbData = data;
    document.getElementById("banner-text").textContent = data.disclaimer;
    document.getElementById("headline-text").textContent = data.headline;
    document.getElementById("claim-boundary").textContent = data.claim_boundary;
    document.getElementById("collapse-note").textContent = data.prediction_collapse_note;

    const vacSel = document.getElementById("detail-vaccine");
    vacSel.innerHTML = (data.vaccines || [])
      .map((v) => `<option value="${escapeHtml(v)}">${escapeHtml(v)}</option>`)
      .join("");

    renderSummaryTable(data);
    renderMappings(data);
    renderMethodsAndLimitations(data);
    renderAllCharts(data);

    document.getElementById("multiples-metric").addEventListener("change", () => {
      renderAllCharts(data);
    });
    vacSel.addEventListener("change", () => {
      document.getElementById("detail-predictor").innerHTML = "";
      renderAllCharts(data);
    });
    document.getElementById("detail-predictor").addEventListener("change", () => {
      renderAllCharts(data);
    });
  }

  initThemeToggle();
  initCopyButtons();

  fetch("data/results.json")
    .then((resp) => {
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status}`);
      }
      return resp.json();
    })
    .then(bootstrapReport)
    .catch((err) => {
      document.getElementById("headline-text").textContent =
        "Could not load data/results.json (" +
        err.message +
        "). Run `uv run vtb all` and serve `report/` over HTTP.";
    });
})();
