(() => {
  "use strict";

  const viewer = document.getElementById("viewer");
  const announcement = document.getElementById("announcement");
  const data = window.TIME_MACHINE_DATA;

  if (!data || !data.benchmark?.seeds?.length || !data.cases?.length || !data.runs?.length) {
    viewer.innerHTML = '<p class="empty-state" role="status">Benchmark results are unavailable. Generate <code>results/data.js</code>, then reopen this page.</p>';
    return;
  }

  const formatInteger = new Intl.NumberFormat("en");
  const formatDecimal = new Intl.NumberFormat("en", { maximumFractionDigits: 3 });
  const formatPercent = new Intl.NumberFormat("en", { style: "percent", maximumFractionDigits: 1 });
  const htmlEscapes = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
  const methods = [
    { id: "lexical", label: "Lexical" },
    { id: "tracin", label: "TracIn" },
    { id: "warm_retrain", label: "Warm retrain" },
  ];
  const { benchmark, cases, runs, summary } = data;
  const families = new Map(data.families.map((family) => [family.id, family]));
  const documents = new Map(data.documents.map((document) => [document.id, document]));
  const runsBySeed = new Map(benchmark.seeds.map((seed) => [seed, new Map()]));
  for (const run of runs) {
    runsBySeed.get(run.seed)?.set(run.intervention, run);
  }

  const state = {
    seed: benchmark.seeds[0],
    caseId: cases[0].id,
    mode: "family",
    familyId: cases[0].support_family,
    documentId: null,
    probeId: cases[0].probes[0]?.id,
  };

  function escaped(value) {
    return String(value ?? "").replace(/[&<>"']/g, (character) => htmlEscapes[character]);
  }

  function number(value, formatter = formatDecimal) {
    return Number.isFinite(value) ? formatter.format(value) : "—";
  }

  function count(total, denominator) {
    return Number.isFinite(total) && Number.isFinite(denominator)
      ? `${number(total, formatInteger)} of ${number(denominator, formatInteger)}`
      : "—";
  }

  function activeRuns() {
    return runsBySeed.get(state.seed);
  }

  function activeCase() {
    return cases.find((caseEntry) => caseEntry.id === state.caseId);
  }

  function activeDocuments(family = state.familyId) {
    return [...documents.values()].filter((document) => (
      document.family === family && activeRuns().has(`doc:${document.id}`)
    ));
  }

  function activeFamilies() {
    return [...families.values()].filter((family) => (
      state.mode === "family"
        ? activeRuns().has(`family:${family.id}`)
        : activeDocuments(family.id).length > 0
    ));
  }

  function resolveSelection() {
    const choices = activeFamilies();
    if (!choices.some((family) => family.id === state.familyId)) {
      state.familyId = choices.find((family) => family.id === activeCase().support_family)?.id
        ?? choices[0]?.id;
    }

    const articles = activeDocuments();
    if (!articles.some((article) => article.id === state.documentId)) {
      state.documentId = articles[0]?.id;
    }
  }

  function option(id, label, selected) {
    return `<option value="${escaped(id)}"${selected ? " selected" : ""}>${escaped(label)}</option>`;
  }

  function metric(label, numerator, denominator) {
    return `<div class="metric"><dt>${label}</dt><dd>${count(numerator, denominator)}</dd></div>`;
  }

  function renderControls() {
    const canRemoveFamily = [...activeRuns().keys()].some((key) => key.startsWith("family:"));
    const canRemoveDocument = [...activeRuns().keys()].some((key) => key.startsWith("doc:"));
    const caseButtons = cases.map((caseEntry) => `
      <button class="case-choice" type="button" data-case="${escaped(caseEntry.id)}"
        data-focus="case:${escaped(caseEntry.id)}" aria-pressed="${caseEntry.id === state.caseId}">
        ${escaped(caseEntry.title)}
      </button>`).join("");
    const familyOptions = activeFamilies().map((family) => option(family.id, family.title, family.id === state.familyId));
    const articleOptions = activeDocuments().map((article) => option(article.id, article.title, article.id === state.documentId));
    return `
      <aside class="panel controls" aria-labelledby="control-heading">
        <form>
          <div class="control-section">
            <h2 id="control-heading">Wiki cases</h2>
            <div class="choice-list" role="group" aria-label="Select a case">${caseButtons}</div>
          </div>
          <div class="control-section">
            <h3>Remove a training source</h3>
            <div class="segmented" role="group" aria-label="Removal type">
              <button type="button" data-mode="family" data-focus="mode:family" aria-pressed="${state.mode === "family"}"${canRemoveFamily ? "" : " disabled"}>Whole family</button>
              <button type="button" data-mode="doc" data-focus="mode:doc" aria-pressed="${state.mode === "doc"}"${canRemoveDocument ? "" : " disabled"}>One article</button>
            </div>
            <div class="select-wrap">
              <label for="family-picker">Source family</label>
              <select id="family-picker" data-focus="family" data-control="family"${familyOptions.length ? "" : " disabled"}>
                ${familyOptions.join("") || option("", "No stored family", true)}
              </select>
            </div>
            ${state.mode === "doc" ? `
              <div class="select-wrap">
                <label for="document-picker">Article</label>
                <select id="document-picker" data-focus="document" data-control="document"${articleOptions.length ? "" : " disabled"}>
                  ${articleOptions.join("") || option("", "No stored article", true)}
                </select>
              </div>` : ""}
            <p class="note">Each selection loads one precomputed retraining run.</p>
          </div>
        </form>
      </aside>`;
  }

  function probability(label, value, kind) {
    const width = Number.isFinite(value) ? 100 * Math.min(1, Math.max(0, value)) : 0;
    let display = number(value, formatPercent);
    if (value > 0 && value < 0.0005) display = `&lt;${formatPercent.format(0.001)}`;
    if (value < 1 && value > 0.9995) display = `&gt;${formatPercent.format(0.999)}`;
    return `
      <div class="probability">
        <div class="prob-label"><strong>${escaped(label)}</strong> <span>${display}</span></div>
        <div class="track" aria-hidden="true"><div class="fill ${kind}" style="width:${width}%"></div></div>
      </div>`;
  }

  function renderRun(label, prediction, probe, branch = false) {
    return `
      <div class="run" data-branch="${branch}">
        <div class="run-label">${label}</div>
        ${prediction ? `
          <div class="answer">${escaped(prediction.answer)}</div>
          ${probability(probe.original, prediction.original_probability, "original")}
          ${probability(probe.alternative, prediction.alternative_probability, "alternative")}
          <p class="margin">Original-answer margin ${number(prediction.margin)}</p>
        ` : '<p class="note">No prediction for this run and probe.</p>'}
      </div>`;
  }

  function renderComparison(caseEntry, probe, intervention, removed) {
    const baseline = activeRuns().get("baseline")?.predictions?.[caseEntry.id]?.[probe?.id];
    const branch = activeRuns().get(intervention)?.predictions?.[caseEntry.id]?.[probe?.id];
    const flip = Boolean(baseline && branch && baseline.answer !== branch.answer);
    const delta = baseline && branch ? branch.original_probability - baseline.original_probability : NaN;
    const deltaText = Number.isFinite(delta) ? `${delta > 0 ? "+" : ""}${number(delta * 100)} pp` : "—";
    const seedOptions = benchmark.seeds.map((seed) => option(seed, seed, seed === state.seed));
    const probeButtons = caseEntry.probes.map((item) => `
      <button type="button" class="probe-choice" data-probe="${escaped(item.id)}"
        data-focus="probe:${escaped(item.id)}" aria-pressed="${item.id === state.probeId}">${escaped(item.label)}</button>`).join("");
    return `
      <section class="panel" aria-labelledby="case-heading">
        <div class="comparison-header">
          <div>
            <h2 id="case-heading">${escaped(caseEntry.title)}</h2>
            <p class="note">${removed ? `Removing ${escaped(removed.title)}` : "No removal available for this seed"}</p>
          </div>
          <div class="seed-picker">
            <label for="seed-picker">Training seed</label>
            <select id="seed-picker" data-focus="seed" data-control="seed">${seedOptions.join("")}</select>
          </div>
        </div>
        ${probe ? `
          ${caseEntry.probes.length > 1 ? `<div class="probes" role="group" aria-label="Choose a question">${probeButtons}</div>` : ""}
          <p class="query">${escaped(probe.prompt)}</p>
          <div class="run-grid">
            ${renderRun("Baseline · All sources", baseline, probe)}
            ${renderRun("Retrain · Source removed", branch, probe, true)}
          </div>
          ${baseline && branch ? `
            <div class="run-outcome" data-flip="${flip}">
              <strong>${flip ? "Answer changed" : "Answer stayed the same"}</strong>
              <span>Original-answer probability ${deltaText}</span>
            </div>` : ""}
          <p class="note">The designated original answer is <strong>${escaped(probe.original)}</strong>. Probabilities are normalized over the two displayed answers.</p>
        ` : '<p class="note">No questions are available for this case.</p>'}
      </section>`;
  }

  function renderSources(removed) {
    const articles = !removed ? [] : state.mode === "doc" ? [removed] : [...documents.values()]
      .filter((article) => article.family === state.familyId);
    if (!articles.length) return "";
    const list = articles.map((article) => {
      const examples = article.examples ?? [];
      const label = `${examples.length} training ${examples.length === 1 ? "example" : "examples"}`;
      const shownExamples = examples.length ? `<ul>${examples.map((example) => `<li>${escaped(example)}</li>`).join("")}</ul>` : "";
      return `
        <details>
          <summary>${escaped(article.title)} <span>${label}</span></summary>
          ${shownExamples}
        </details>`;
    }).join("");
    return `
      <section class="panel" aria-labelledby="source-heading">
        <h3 id="source-heading">Removed training material</h3>
            <p class="note">${articles.length === 1 ? "1 article" : `${articles.length} articles`} replaced with neutral text in this retraining run.</p>
        <div class="source-list">${list}</div>
      </section>`;
  }

  function renderAttribution(caseEntry) {
    const rows = (data.attribution ?? []).filter((entry) => entry.case_id === caseEntry.id && entry.seed === state.seed);
    const winners = new Map(methods.map(({ id }) => {
      const ranked = rows.filter((row) => Number.isFinite(row.scores?.[id])).sort((a, b) => (
        b.scores[id] - a.scores[id] || (a.family < b.family ? -1 : Number(a.family > b.family))
      ));
      return [id, ranked[0]?.family];
    }));
    const tableRows = rows.map((row) => `
      <tr${state.mode === "family" && row.family === state.familyId ? ' class="selected-row"' : ""}>
        <th scope="row">${escaped(families.get(row.family)?.title ?? row.family)}</th>
        <td class="number">${number(row.actual_drop)}</td>
        <td>${row.flip ? "Yes" : "No"}</td>
        ${methods.map(({ id }) => {
          const score = number(row.scores?.[id]);
          const strongest = row.family === winners.get(id);
          return `<td class="number">${strongest ? `<strong>${score}</strong><span class="sr-only"> (top estimate)</span>` : score}</td>`;
        }).join("")}
      </tr>`).join("");
    const methodSummary = methods.map(({ id, label }) => {
      const entry = summary?.methods?.[id];
      return entry ? `<div>${label} <span>${count(entry.top1_correct, entry.evaluated)}</span>
        · ${number(entry.pairwise_agreement, formatPercent)} pairwise agreement</div>` : "";
    }).join("");
    return `
      <section class="panel" aria-labelledby="attribution-heading">
        <h3 id="attribution-heading">Which training family mattered?</h3>
        <p class="note">All family rankings use the primary question.</p>
        ${rows.length ? `
          <div class="table-scroll" tabindex="0" role="region" aria-label="Estimated and measured effects by training family">
            <table>
              <thead>
                <tr>
                  <th scope="col">Training family</th>
                  <th scope="col" class="number">Measured drop<br>(log odds)</th>
                  <th scope="col">Original<br>flipped</th>
                  ${methods.map(({ label }) => `<th scope="col" class="number">${label}</th>`).join("")}
                </tr>
              </thead>
              <tbody>${tableRows}</tbody>
            </table>
          </div>
          <p class="note">Measured drop is the baseline margin minus the retrained margin. A negative value means the removal strengthened the original answer. Higher estimator scores predict greater drops. Each method’s top family is bold, with scores on its own scale.</p>
        ` : '<p class="note">No attribution was recorded for this case and seed.</p>'}
        ${methodSummary ? `
          <div class="method-summary" aria-label="Benchmark-wide top family accuracy">${methodSummary}</div>
          <p class="note">Counts show how often the top-ranked family flipped the answer among baseline-correct runs with a flip available. Pairwise agreement shows how often the method ordered two families the same way as the full retrains.</p>
        ` : ""}
      </section>`;
  }

  function renderScope() {
    return `
      <details class="scope">
        <summary>Benchmark details</summary>
        <p>${number(benchmark.seeds.length, formatInteger)} training seeds · ${number(benchmark.base_steps, formatInteger)} base steps · ${number(benchmark.train_steps, formatInteger)} training steps per retrain · ${number(benchmark.warm_steps, formatInteger)} steps for the warm-retrain estimate</p>
        <p>The baseline and removal branch use the same seed. The experiment measures changes for this model, source collection, and set of two-answer questions. The signed margin is the log probability of the original answer minus the log probability of the alternative.</p>
        <p>The benchmark totals use the primary question for each case and measure removal of the designated support family or its articles. The removal counts include runs whose matched baseline chose the original answer.</p>
      </details>`;
  }

  function render(focusId, announce = false) {
    const previousListOffset = viewer.querySelector(".choice-list")?.scrollTop ?? 0;
    resolveSelection();
    const caseEntry = activeCase();
    const probe = caseEntry.probes.find((item) => item.id === state.probeId);
    const intervention = state.mode === "family" ? `family:${state.familyId}` : `doc:${state.documentId}`;
    const removed = state.mode === "family" ? families.get(state.familyId) : documents.get(state.documentId);
    viewer.innerHTML = `
      <dl class="overview" aria-label="Benchmark-wide results">
        ${metric("Correct on primary probes", summary?.baseline_correct, summary?.baseline_total)}
        ${metric("Flips without the supporting family", summary?.family_flips, summary?.family_total)}
        ${metric("Flips without one supporting article", summary?.single_flips, summary?.single_total)}
      </dl>
      <div class="workspace">
        ${renderControls()}
        <div class="main-column">
          ${renderComparison(caseEntry, probe, intervention, removed)}
          ${renderAttribution(caseEntry)}
          ${renderSources(removed)}
          ${renderScope()}
        </div>
      </div>`;
    viewer.querySelector(".choice-list").scrollTop = previousListOffset;
    if (focusId) {
      [...viewer.querySelectorAll("[data-focus]")].find((element) => element.dataset.focus === focusId)
        ?.focus({ preventScroll: true });
    }
    if (announce) {
      const change = viewer.querySelector(".run-outcome strong")?.textContent;
      announcement.textContent = [caseEntry.title, probe?.label, `Seed ${state.seed}`,
        removed ? `Removed ${removed.title}` : "No removal selected", change].filter(Boolean).join(". ");
    }
  }

  viewer.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-focus]");
    if (!button) return;
    if (button.dataset.case !== undefined) {
      if (button.dataset.case === state.caseId) return;
      state.caseId = button.dataset.case;
      const caseEntry = activeCase();
      state.familyId = caseEntry.support_family;
      state.probeId = caseEntry.probes[0]?.id;
    } else if (button.dataset.mode !== undefined) {
      if (button.dataset.mode === state.mode) return;
      state.mode = button.dataset.mode;
    } else if (button.dataset.probe !== undefined) {
      if (button.dataset.probe === state.probeId) return;
      state.probeId = button.dataset.probe;
    }
    render(button.dataset.focus, true);
  });

  viewer.addEventListener("change", (event) => {
    const { value, dataset } = event.target;
    if (dataset.control === "family") state.familyId = value;
    if (dataset.control === "document") state.documentId = value;
    if (dataset.control === "seed") state.seed = Number(value);
    render(dataset.focus, true);
  });

  render();
})();
