// Entrant slots stay stable even when a Swiss pairing changes position within its pool.
const byId = id => document.getElementById(id);
const bracketSize = () => Number(byId("bracket-format").value);
const cardGroups = [
    ["picks_3_0", "3–0", "Undefeated", 2],
    ["picks_qual", "3–1 or 3–2", "Advance", 6],
    ["picks_0_3", "0–3", "Winless", 2],
];
const emptyCard = () => Object.fromEntries(cardGroups.map(([key, , , size]) => [key, Array(size).fill(null)]));
const SWISS_COLUMNS = [
    {pools: [["0-0", 8]]},
    {pools: [["1-0", 4], ["0-1", 4]]},
    {pools: [["2-0", 2], ["1-1", 4], ["0-2", 2]]},
    {topOutcomes: [["3-0", 2]], pools: [["2-1", 3], ["1-2", 3]], bottomOutcomes: [["0-3", 2]]},
    {topOutcomes: [["3-1", 3], ["3-2", 3]], pools: [["2-2", 3]], bottomOutcomes: [["1-3", 3], ["2-3", 3]]},
];
const SWISS_CONNECTORS = [
    ["0-0", "1-0", "win"], ["1-0", "2-0", "win"], ["0-1", "1-1", "win"],
    ["2-0", "3-0", "win"], ["1-1", "2-1", "win"], ["0-2", "1-2", "win"],
    ["2-1", "3-1", "win"], ["1-2", "2-2", "win"], ["2-2", "3-2", "win"],
    ["0-0", "0-1", "loss"], ["1-0", "1-1", "loss"], ["0-1", "0-2", "loss"],
    ["2-0", "2-1", "loss"], ["1-1", "1-2", "loss"], ["0-2", "0-3", "loss"],
    ["2-1", "2-2", "loss"], ["1-2", "1-3", "loss"], ["2-2", "2-3", "loss"],
];
let scenario = null;
let winnerPicks = {};
let pickemCard = emptyCard();
let drawRevision = 0;
let forecastRevision = 0;
let runningForecast = null;
let drawPending = false;

function saveTournament() {
    try {
        localStorage.setItem(`cs2-bracket-v1-${bracketSize()}`, JSON.stringify({
            teams: collectBracketTeams(), picks: winnerPicks, card: pickemCard,
            bo3: byId("bracket-bo3-only").checked, eventLabel: bracketLastEventLabel,
            series: byId("bracket-series-format").value, final: byId("bracket-grand-final-format").value,
        }));
    } catch { /* Editing is available when browser storage is disabled. */ }
}

function loadTournament() {
    let draft;
    try { draft = JSON.parse(localStorage.getItem(`cs2-bracket-v1-${bracketSize()}`)); } catch {}
    bracketLastTeams = Array.isArray(draft?.teams) ? draft.teams : [];
    winnerPicks = draft?.picks || {};
    pickemCard = emptyCard();
    for (const [key, , , size] of cardGroups) {
        if (draft?.card?.[key]?.length === size) pickemCard[key] = draft.card[key];
    }
    bracketLastEventLabel = draft?.eventLabel || "";
    byId("bracket-series-format").value = draft?.series || "bo3";
    byId("bracket-grand-final-format").value = draft?.final || "bo5";
    byId("bracket-bo3-only").checked = Boolean(draft?.bo3);
    byId("bracket-entrants").open = !Array.from({length: bracketSize()}, (_, i) => bracketLastTeams[i]?.trim()).every(Boolean);
    scenario = null;
    invalidateForecast();
    renderEditableBracket(bracketLastTeams);
    refreshDraw();
}

function replaceEntrants(teams) {
    bracketLastTeams = teams;
    winnerPicks = {};
    pickemCard = emptyCard();
    scenario = null;
    invalidateForecast();
    renderEditableBracket(teams);
    refreshDraw();
    saveTournament();
}

function invalidateForecast() {
    forecastRevision++;
    runningForecast = null;
    bracketLastResult = null;
    byId("bracket-board").replaceChildren();
    showBracketWarning();
    byId("bracket-summary").textContent = bracketSize() === 16
        ? "Choose a winner to record a result. Later pairings open as soon as both opponents are certain."
        : "Choose winners or advance a team directly. Simulate to forecast the remaining path to the title.";
    updateRunButtons();
}

function updateRunButtons() {
    const busy = runningForecast !== null;
    byId("bracket-run").disabled = busy || drawPending || !scenario;
    byId("bracket-run").textContent = busy ? "Simulating…" : "Simulate";
    if (byId("search-pickems")) byId("search-pickems").disabled = busy || drawPending || !scenario;
    if (byId("score-card")) byId("score-card").disabled = busy || drawPending || !scenario || !completeCard();
}

async function refreshDraw(focus = null) {
    const revision = ++drawRevision;
    drawPending = true;
    const draw = byId("scenario-draw");
    draw.inert = true;
    updateRunButtons();
    try {
        const response = await fetch("/api/bracket/state", {
            method: "POST", headers: {"Content-Type": "application/json"},
            body: JSON.stringify({format: bracketSize(), picks: winnerPicks}),
        });
        const data = await response.json();
        if (revision !== drawRevision) return;
        if (!response.ok) throw new Error(data.error || "Could not resolve the draw.");
        const removed = Object.keys(winnerPicks).length - Object.keys(data.picks).length;
        scenario = data;
        winnerPicks = data.picks;
        renderScenario();
        if (removed) byId("bracket-summary").textContent = `${removed} dependent result${removed === 1 ? " was" : "s were"} cleared after the draw changed.`;
        saveTournament();
    } catch (error) {
        if (revision !== drawRevision) return;
        scenario = null;
        draw.innerHTML = '<button class="secondary-button" type="button" data-retry>Retry draw</button>';
        byId("bracket-summary").textContent = error.message;
    } finally {
        if (revision === drawRevision) {
            draw.inert = false;
            drawPending = false;
            updateRunButtons();
            if (focus) draw.querySelector(focus)?.focus({preventScroll: true});
        }
    }
}

function renderRoster(count, teams) {
    const pairs = count === 16 ? Array.from({length: 8}, (_, i) => [i, i + 8])
        : count === 6 ? [[2, 5], [3, 4], [0], [1]]
        : Array.from({length: count / 2}, (_, i) => [i * 2, i * 2 + 1]);
    byId("bracket-roster").innerHTML = pairs.map((pair, i) => `
        <div class="entrant-pair">
            <strong>${pair.length === 1 ? "Semi-final bye" : `Match ${i + 1}`}</strong>
            ${pair.map(slot => `<label><span>#${slot + 1}</span>
                <input class="bracket-team-input" data-bracket-slot="${slot}" list="team-options" autocomplete="off"
                    aria-label="Team in slot ${slot + 1}" placeholder="Team name" value="${escapeText(teams[slot] || "")}" required></label>`).join("")}
        </div>`).join("");
}

function completeCard() {
    return Object.values(pickemCard).flat().every(Number.isInteger);
}

function stageFinishes(records, name) {
    return ["3-0", "3-1", "3-2", "0-3", "1-3", "2-3"].map(record => {
        const group = records.flatMap((value, i) => value === record ? [name(i)] : []);
        return group.length ? `<div><strong>${record} · ${record.startsWith("3") ? "Qualified" : "Eliminated"}</strong> ${group.join(", ")}</div>` : "";
    }).join("");
}

function renderCardEditor(teams) {
    const panel = byId("card-editor");
    panel.hidden = bracketSize() !== 16;
    if (panel.hidden) return;
    const used = Object.values(pickemCard).flat().filter(Number.isInteger);
    const score = bracketLastResult?.pickem_score;
    panel.innerHTML = `<div class="card-editor-heading"><div><h2>Your Swiss Pick’Em</h2>
        <p>Score one point per correct team. Five points wins the card.</p></div>
        <strong class="card-score">${score ? `${pct(score.success_probability)} chance of 5+<small>${score.expected_correct.toFixed(2)} expected points</small>` : `${used.length} / 10 selected`}</strong></div>
        <div class="card-fields">${cardGroups.map(([key, record, title]) => `<fieldset>
            <legend>${record} <span>${title}</span></legend><div>${pickemCard[key].map((chosen, slot) =>
                `<select data-card-group="${key}" data-card-slot="${slot}" aria-label="${title} pick ${slot + 1}">
                <option value="">Pick team</option>${teams.map((team, i) => !team.trim() ? "" : `<option value="${i}" ${chosen === i ? "selected" : used.includes(i) ? "disabled" : ""}>${escapeText(team)}</option>`).join("")}</select>`
            ).join("")}</div></fieldset>`).join("")}</div>
        <div class="button-row"><button class="primary-button" type="submit" id="score-card">Score my card</button>
        <button class="secondary-button" type="submit" id="search-pickems">Find best cards</button></div>`;
    updateRunButtons();
}

function pickemBadgeForTeam(seedIndex) {
    if (pickemCard.picks_3_0.includes(seedIndex)) return '<em class="swiss-pick-badge is-3-0">3-0</em>';
    if (pickemCard.picks_qual.includes(seedIndex)) return '<em class="swiss-pick-badge is-adv">ADV</em>';
    if (pickemCard.picks_0_3.includes(seedIndex)) return '<em class="swiss-pick-badge is-0-3">0-3</em>';
    return "";
}

function renderSwissOutcomeBox(groups, tone, records, teams, nameFn) {
    return `<div class="swiss-outcome is-${tone}">${groups.map(([record, size]) => {
        const matched = records.flatMap((value, idx) => value === record ? [idx] : []);
        const slots = Array.from({length: size}, (_, slotIdx) => {
            if (slotIdx >= matched.length) {
                return '<span class="swiss-outcome-slot is-empty" aria-hidden="true">—</span>';
            }
            const i = matched[slotIdx];
            const rawName = (teams[i] || "").trim() || `Slot ${i + 1}`;
            return `<span class="swiss-outcome-slot is-filled" title="#${i + 1} ${escapeText(rawName)}">
                <span class="swiss-outcome-name">${nameFn(i)}</span>${pickemBadgeForTeam(i)}</span>`;
        }).join("");
        return `<div class="swiss-outcome-group" data-node="${record}">
            <div class="swiss-outcome-title">${record}</div>
            <div class="swiss-outcome-slots" style="--slots:${size}">${slots}</div>
        </div>`;
    }).join("")}</div>`;
}

function renderSwissMatch(match, teams, nameFn) {
    if (!match?.id) {
        return `<div class="swiss-match is-pending" aria-label="Matchup pending">
            <span class="swiss-team-placeholder">TBD</span>
            <span class="swiss-vs" aria-hidden="true">vs</span>
            <span class="swiss-team-placeholder">TBD</span>
        </div>`;
    }
    const picked = winnerPicks[match.id];
    const hasWinner = picked === match.teams[0] || picked === match.teams[1];
    const teamBtn = i => {
        const rawName = (teams[i] || "").trim() || `Slot ${i + 1}`;
        const disabled = !teams[i]?.trim();
        const pressed = picked === i;
        const loser = hasWinner && !pressed;
        return `<button type="button" class="swiss-team" data-match="${match.id}" data-winner="${i}"
            aria-pressed="${pressed}" data-loser="${loser}" title="#${i + 1} ${escapeText(rawName)}" ${disabled ? "disabled" : ""}>
            <span class="swiss-team-name">${nameFn(i)}</span></button>`;
    };
    return `<div class="swiss-match${hasWinner ? " has-winner" : ""}">
        ${teamBtn(match.teams[0])}<span class="swiss-vs" aria-hidden="true">vs</span>${teamBtn(match.teams[1])}
    </div>`;
}

function renderSwissStage(teams, nameFn) {
    const isBo3Only = byId("bracket-bo3-only").checked;
    const records = scenario?.records || [];
    const columns = SWISS_COLUMNS.map((col, colIdx) => {
        const roundMatches = scenario?.rounds?.[colIdx]?.matches || [];
        const byPool = new Map();
        for (const m of roundMatches) {
            if (!byPool.has(m.pool)) byPool.set(m.pool, []);
            byPool.get(m.pool).push(m);
        }
        const playableMatches = roundMatches.filter(m => m.id && teams[m.teams[0]]?.trim() && teams[m.teams[1]]?.trim());
        const hasPicks = roundMatches.some(m => m.id && winnerPicks[m.id] != null);
        const controls = `<div class="swiss-round-controls" role="group" aria-label="Round ${colIdx + 1} quick actions">
            <button type="button" class="swiss-ctrl-btn" data-round-action="reset" data-round-index="${colIdx}" ${hasPicks ? "" : "disabled"}>Reset</button>
            <button type="button" class="swiss-ctrl-btn is-icon" data-round-action="random" data-round-index="${colIdx}" title="Randomize Round ${colIdx + 1}" aria-label="Randomize Round ${colIdx + 1}" ${playableMatches.length ? "" : "disabled"}>⇄</button>
            <button type="button" class="swiss-ctrl-btn" data-round-action="higher" data-round-index="${colIdx}" title="Pick higher seed for Round ${colIdx + 1}" ${playableMatches.length ? "" : "disabled"}>Higher seed</button>
        </div>`;
        const top = col.topOutcomes ? renderSwissOutcomeBox(col.topOutcomes, "qualified", records, teams, nameFn) : "";
        const pools = col.pools.map(([pool, count]) => {
            const format = isBo3Only || pool.includes("2") ? "BO3" : "BO1";
            const poolMatches = byPool.get(pool) || [];
            const rows = Array.from({length: count}, (_, idx) => renderSwissMatch(poolMatches[idx], teams, nameFn)).join("");
            return `<section class="swiss-pool" aria-label="Pool ${pool}">
                <div class="swiss-pool-header"><span>${pool}</span><small>${format}</small></div>
                <div class="swiss-pool-matches" data-node="${pool}">${rows}</div>
            </section>`;
        }).join("");
        const bottom = col.bottomOutcomes ? renderSwissOutcomeBox(col.bottomOutcomes, "eliminated", records, teams, nameFn) : "";
        return `<div class="swiss-column">${controls}${top}${pools}${bottom}</div>`;
    }).join("");
    return `<div class="swiss-stage"><svg class="swiss-connectors" aria-hidden="true"></svg><div class="swiss-columns">${columns}</div></div>`;
}

function drawSwissConnectors() {
    const draw = byId("scenario-draw");
    if (!draw?.classList.contains("is-swiss")) return;
    const stage = draw.querySelector(".swiss-stage");
    const svg = stage?.querySelector(".swiss-connectors");
    if (!stage || !svg) return;
    const stageRect = stage.getBoundingClientRect();
    if (!stageRect.width || !stageRect.height) return;
    svg.setAttribute("viewBox", `0 0 ${stageRect.width} ${stageRect.height}`);
    svg.setAttribute("width", stageRect.width);
    svg.setAttribute("height", stageRect.height);
    const lines = [];
    for (const [from, to, type] of SWISS_CONNECTORS) {
        const fromEl = stage.querySelector(`[data-node="${from}"]`);
        const toEl = stage.querySelector(`[data-node="${to}"]`);
        if (!fromEl || !toEl) continue;
        const fromRect = fromEl.getBoundingClientRect();
        const toRect = toEl.getBoundingClientRect();
        const x1 = fromRect.right - stageRect.left;
        const y1 = fromRect.top + fromRect.height / 2 - stageRect.top;
        const x2 = toRect.left - stageRect.left;
        const y2 = toRect.top + toRect.height / 2 - stageRect.top;
        lines.push(`<line class="swiss-connector is-${type}" x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke-dasharray="4 3" />`);
    }
    svg.innerHTML = lines.join("");
}

function drawPlayoffConnectors() {
    const draw = byId("scenario-draw");
    if (!draw?.classList.contains("is-playoff")) return;
    const stage = draw.querySelector(".playoff-stage");
    const svg = stage?.querySelector(".playoff-connectors");
    if (!stage || !svg) return;
    const stageRect = stage.getBoundingClientRect();
    if (!stageRect.width || !stageRect.height) return;
    svg.setAttribute("viewBox", `0 0 ${stageRect.width} ${stageRect.height}`);
    svg.setAttribute("width", stageRect.width);
    svg.setAttribute("height", stageRect.height);
    const byFixtureId = new Map(
        [...stage.querySelectorAll(".draw-fixture[data-fixture-id]")].map(el => [el.dataset.fixtureId, el]),
    );
    const paths = [];
    for (const targetEl of byFixtureId.values()) {
        const sources = (targetEl.dataset.sources || "").split("|").filter(Boolean);
        if (!sources.length) continue;
        const toRect = targetEl.getBoundingClientRect();
        const x2 = toRect.left - stageRect.left;
        const y2 = toRect.top + toRect.height / 2 - stageRect.top;
        for (const sourceId of sources) {
            const fromEl = byFixtureId.get(sourceId);
            if (!fromEl) continue;
            const fromRect = fromEl.getBoundingClientRect();
            const x1 = fromRect.right - stageRect.left;
            const y1 = fromRect.top + fromRect.height / 2 - stageRect.top;
            const midX = (x1 + x2) / 2;
            const d = Math.abs(y1 - y2) < 1
                ? `M ${x1.toFixed(1)} ${y1.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)}`
                : `M ${x1.toFixed(1)} ${y1.toFixed(1)} H ${midX.toFixed(1)} V ${y2.toFixed(1)} H ${x2.toFixed(1)}`;
            paths.push(`<path class="playoff-connector" d="${d}" />`);
        }
    }
    svg.innerHTML = paths.join("");
}

if (typeof ResizeObserver !== "undefined" && byId("scenario-draw")) {
    new ResizeObserver(() => {
        drawSwissConnectors();
        drawPlayoffConnectors();
    }).observe(byId("scenario-draw"));
}
if (byId("scenario-draw")) {
    byId("scenario-draw").addEventListener("toggle", () => requestAnimationFrame(drawPlayoffConnectors), true);
}

function renderScenario() {
    const teams = collectBracketTeams();
    const name = i => escapeText(teams[i]?.trim() || `Slot ${i + 1}`);
    const button = (id, i) => `<button type="button" class="winner-choice" data-match="${id}" data-winner="${i}"
        aria-pressed="${winnerPicks[id] === i}" ${teams[i]?.trim() ? "" : "disabled"}>
        <small>${i + 1}</small><span>${name(i)}</span>${winnerPicks[id] === i ? '<b aria-hidden="true">✓</b>' : ""}</button>`;
    byId("bracket-picked-count").textContent = `${Object.keys(winnerPicks).length} / ${({4: 3, 6: 5, 8: 7, 16: 33})[bracketSize()]} winners selected`;
    byId("bracket-reset-picks").disabled = !Object.keys(winnerPicks).length;
    const draw = byId("scenario-draw");
    const finishes = byId("stage-finishes");
    const isSwiss = bracketSize() === 16;
    draw.classList.toggle("is-swiss", isSwiss);
    draw.classList.toggle("is-playoff", !isSwiss);
    if (isSwiss) {
        draw.style.removeProperty("--rounds");
        draw.innerHTML = renderSwissStage(teams, name);
        finishes.hidden = true;
        finishes.replaceChildren();
        requestAnimationFrame(drawSwissConnectors);
    } else {
        const rounds = scenario?.rounds || [];
        const roundFormat = byId("bracket-series-format").value.toUpperCase();
        const finalFormat = byId("bracket-grand-final-format").value.toUpperCase();
        draw.style.removeProperty("--rounds");
        draw.innerHTML = `<div class="playoff-stage" style="--rounds:${rounds.length || 1}">
            <svg class="playoff-connectors" aria-hidden="true"></svg>
            <div class="playoff-columns">${rounds.map(round => {
                return `<section class="draw-round playoff-round"><h3>${round.name}</h3><div class="playoff-round-matches">${round.matches.map(match => {
                    if (!match.id) return '<div class="pending-fixture" aria-label="Matchup pending">Awaiting results</div>';
                    let body = match.sides.map((side, index) => side.length === 1 ? button(match.id, side[0])
                        : `<label class="advance-choice"><span>Winner of ${escapeText(match.sources[index])}</span>
                            <select data-advance="${match.id}" aria-label="Advance a team through ${match.id}">
                            <option value="">Advance a team…</option>${side.filter(i => teams[i]?.trim()).map(i =>
                                `<option value="${i}">${name(i)}</option>`).join("")}</select></label>`).join("");
                    const forecast = bracketResultByLabel(match.id);
                    if (forecast) {
                        body += `<details class="fixture-forecast"><summary>Win probabilities</summary>${
                            Object.entries(forecast.outcomes).sort((a,b) => b[1]-a[1]).map(([team, prob]) =>
                                `<div><span>${escapeText(team)}</span><strong>${pct(prob)}</strong></div>`).join("")}</details>`;
                    }
                    const matchSources = (match.sources || []).filter(src => typeof src === "string").join("|");
                    const matchFormat = match.id === "Grand final" ? finalFormat : roundFormat;
                    return `<div class="draw-fixture" data-fixture-id="${escapeText(match.id)}" data-sources="${escapeText(matchSources)}">
                        <h4><span>${escapeText(match.id)}</span><small>${matchFormat}</small></h4>${body}</div>`;
                }).join("")}</div></section>`;
            }).join("")}</div>
        </div>`;
        finishes.hidden = true;
        finishes.replaceChildren();
        requestAnimationFrame(drawPlayoffConnectors);
    }
    renderCardEditor(teams);
}

function chooseWinner(id, seed, direct = false) {
    if (drawPending || !scenario) return;
    if (winnerPicks[id] === seed) {
        delete winnerPicks[id];
    } else {
        if (direct) {
            // Selecting a finalist also records the wins needed on that team's route.
            const fixtures = new Map(scenario.rounds.flatMap(r => r.matches.map(m => [m.id, m])));
            let match = fixtures.get(id);
            while (match) {
                winnerPicks[match.id] = seed;
                const side = match.sides.findIndex(entrants => entrants.includes(seed));
                match = fixtures.get(match.sources[side]);
            }
        }
        winnerPicks[id] = seed;
    }
    invalidateForecast();
    refreshDraw(`[data-match="${id}"][data-winner="${seed}"]`);
}

function useSuggestedCard() {
    const combo = getActivePickemCombination()?.combo;
    if (!combo) return;
    const teams = collectBracketTeams().map(team => team.trim());
    forecastRevision++;
    runningForecast = null;
    for (const [key] of cardGroups) pickemCard[key] = combo[key].map(team => teams.indexOf(team));
    bracketLastResult.pickem_score = combo;
    renderScenario();
    saveTournament();
    byId("card-editor").scrollIntoView({block: "center"});
}

byId("scenario-draw").addEventListener("click", event => {
    const roundBtn = event.target.closest("[data-round-action]");
    if (roundBtn) {
        if (drawPending || !scenario) return;
        const action = roundBtn.dataset.roundAction;
        const roundIdx = Number(roundBtn.dataset.roundIndex);
        const matches = scenario.rounds?.[roundIdx]?.matches || [];
        const teams = collectBracketTeams();
        if (action === "reset") {
            for (const m of matches) {
                if (m.id) delete winnerPicks[m.id];
            }
        } else if (action === "higher" || action === "random") {
            for (const m of matches) {
                if (!m.id) continue;
                const [a, b] = m.teams || [];
                if (!teams[a]?.trim() || !teams[b]?.trim()) continue;
                winnerPicks[m.id] = action === "higher" ? a : (Math.random() < 0.5 ? a : b);
            }
        }
        invalidateForecast();
        refreshDraw();
        return;
    }
    const target = event.target.closest("[data-match]");
    if (target) chooseWinner(target.dataset.match, Number(target.dataset.winner));
    if (event.target.closest("[data-retry]")) refreshDraw();
});
byId("scenario-draw").addEventListener("change", event => {
    if (event.target.matches("[data-advance]") && event.target.value !== "") {
        chooseWinner(event.target.dataset.advance, Number(event.target.value), true);
    }
});
byId("bracket-reset-picks").addEventListener("click", () => {
    winnerPicks = {};
    invalidateForecast();
    refreshDraw();
});
byId("card-editor").addEventListener("change", event => {
    const {cardGroup, cardSlot} = event.target.dataset;
    if (!cardGroup) return;
    pickemCard[cardGroup][Number(cardSlot)] = event.target.value === "" ? null : Number(event.target.value);
    if (runningForecast !== null) byId("bracket-summary").textContent = "Card updated. Simulate again to score these picks.";
    forecastRevision++;
    runningForecast = null;
    if (bracketLastResult) bracketLastResult.pickem_score = null;
    renderScenario();
    byId("card-editor").querySelector(`[data-card-group="${cardGroup}"][data-card-slot="${cardSlot}"]`).focus();
    saveTournament();
});
byId("bracket-roster").addEventListener("input", event => {
    const slot = Number(event.target.dataset.bracketSlot);
    bracketLastEventLabel = "";
    bracketLastTeams = collectBracketTeams();
    // A replacement entrant cannot inherit a completed match.
    for (const round of scenario?.rounds || []) {
        for (const m of round.matches) {
            if (m.teams?.includes(slot) || m.sides?.some(side => side.length === 1 && side[0] === slot)) {
                delete winnerPicks[m.id];
            }
        }
    }
    for (const [key] of cardGroups) pickemCard[key] = pickemCard[key].map(i => i === slot ? null : i);
    invalidateForecast();
    renderScenario();
    if (Object.keys(scenario?.picks || {}).length || drawPending) refreshDraw();
    saveTournament();
});

async function runScenario(event) {
    event.preventDefault();
    if (drawPending || !scenario || runningForecast !== null) return;
    const teams = collectBracketTeams().map(t => t.trim());
    const isSwiss = bracketSize() === 16;
    const revision = ++forecastRevision;
    runningForecast = revision;
    updateRunButtons();
    showBracketWarning();
    const search = isSwiss && event.submitter?.id === "search-pickems";
    byId("bracket-summary").textContent = search ? "Searching for the best cards from this position…" : "Simulating the remaining matches…";
    const payload = {
        format: bracketSize(), teams, picks: winnerPicks,
        series_format: byId("bracket-series-format").value, grand_final_format: byId("bracket-grand-final-format").value,
        bo3_only: byId("bracket-bo3-only").checked, veto_iters: byId("bracket-iters").value,
        swiss_iters: byId("bracket-swiss-iters").value, threshold: byId("bracket-threshold").value,
        search_pickems: search,
    };
    if (isSwiss && completeCard()) payload.pickem_card = Object.fromEntries(
        cardGroups.map(([key]) => [key, pickemCard[key].map(i => teams[i])])
    );
    try {
        const response = await fetch("/api/bracket/simulate", {
            method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload),
        });
        const data = await response.json();
        if (revision !== forecastRevision) return;
        if (!response.ok) throw new Error(data.error || "Simulation failed.");
        renderBracket(data);
        if (search) byId("pickem-section")?.scrollIntoView({block: "start"});
    } catch (error) {
        if (revision === forecastRevision) byId("bracket-summary").textContent = error.message;
    } finally {
        if (runningForecast === revision) {
            runningForecast = null;
            updateRunButtons();
        }
    }
}
