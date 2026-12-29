
/* Translation Studio: the table of lines. Every change is applied at once on the page and sent to the plugin; it is repeated until confirmed. */
(function () {
    if (window.ssEditorReady) return;
    window.ssEditorReady = true;
    let seq = 0, number = 0, waiting = [], timer = 0, sentAt = 0, stop = null, lastPick = null, filter = "", search = "", root = null;
    const audio = new Audio();
    const $ = (selector, from) => (from || document).querySelector(selector);
    const $$ = (selector, from) => [...(from || document).querySelectorAll(selector)];
    const table = () => $("#ss-lines .sl");
    const row = key => $(`.sl-row[data-key="${key}"]`, table());
    const person = voice => $$(".sl-person", table()).find(p => p.dataset.voice === voice);
    const people = () => $$(".sl-person", table()).map(p => ({voice: p.dataset.voice, name: $(".sl-name", p).value.trim() || "—", color: p.style.getPropertyValue("--who")}));
    const box = id => $(`#${id} textarea, #${id} input`);

    function state(text, bad) {
        const place = table() && $(".sl-state", table());
        if (place) { place.textContent = text; place.classList.toggle("bad", !!bad); }
    }

    /* ---- sending ---- */
    function put(value) {
        const field = box("ss-edits");
        if (!field) return false;
        Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field), "value").set.call(field, value);
        field.dispatchEvent(new Event("input", {bubbles: true}));
        return true;
    }
    function send() {
        clearTimeout(timer);
        if (!waiting.length || !table()) return;
        sentAt = Date.now();
        put(JSON.stringify({n: ++number, stamp: table().dataset.stamp, actions: waiting}));
        timer = setTimeout(check, 150);
    }
    function reply() {
        try {
            const answer = JSON.parse(box("ss-answer").value || "null");
            return answer && answer.n === number ? answer : null;
        } catch (e) { return null; }
    }
    function settle(answer) { if (answer && !answer.busy) waiting = waiting.filter(a => a.seq > answer.done); }
    function check() {
        const answer = reply();
        if (answer) {
            if (answer.busy) {
                state("Идёт задача. Правка сохранится, когда она закончится.");
                timer = setTimeout(send, 4000);
                return;
            }
            settle(answer);
            if (waiting.length) return send();
            put("");
            state(answer.stale ? "Реплики изменились: правка не применена" : answer.error ? answer.error : "Сохранено ✓", answer.stale || answer.error);
            return;
        }
        if (Date.now() - sentAt > 15000) {
            state("Не сохранено: нет связи с WanGP. Повторяю…", true);
            return void (timer = setTimeout(send, 2000));
        }
        timer = setTimeout(check, 150);
    }
    function change(action, delay) {
        waiting = waiting.filter(a => !(a.type === action.type && ((a.type === "text" && a.key === action.key) || (a.type === "name" && a.voice === action.voice))));
        waiting.push({...action, seq: ++seq});
        state("Сохраняю…");
        clearTimeout(timer);
        timer = setTimeout(send, delay || 0);
    }

    /* ---- what a change looks like ---- */
    function count() {
        const used = {};
        $$(".sl-row", table()).forEach(r => { used[r.dataset.voice] = (used[r.dataset.voice] || 0) + 1; });
        $$(".sl-person", table()).forEach(p => { $(".sl-count", p).textContent = used[p.dataset.voice] || 0; });
    }
    function show(action) {
        if (action.type === "text") { const r = row(action.key); if (r) { $("textarea", r).value = action.text; grow($("textarea", r)); } }
        if (action.type === "voice") {
            const who = people().find(p => p.voice === action.voice);
            action.keys.forEach(key => {
                const r = row(key);
                if (!r || !who) return;
                r.dataset.voice = action.voice;
                r.style.setProperty("--who", who.color);
                $$(".sl-who", r).forEach(b => b.classList.toggle("on", b.dataset.voice === action.voice));
                if ($(".sl-whose", r)) $(".sl-whose", r).value = action.voice;
            });
            count();
        }
        if (action.type === "name") {
            const p = person(action.voice);
            if (p && $(".sl-name", p) !== document.activeElement) $(".sl-name", p).value = action.name;
            $$(".sl-who", table()).filter(b => b.dataset.voice === action.voice).forEach(b => { b.textContent = action.name; });
            $$("option", table()).filter(o => o.value && o.value === action.voice).forEach(o => { o.textContent = action.name; });
        }
    }
    function grow(area) {
        if (CSS.supports("field-sizing", "content")) return;
        area.style.height = "auto";
        area.style.height = area.scrollHeight + 2 + "px";
    }
    function sift() {
        const word = search.trim().toLowerCase();
        $$(".sl-row", table()).forEach(r => {
            const fits = !filter || (filter === "!" ? !!$(".sl-note, .sl-advice", r) : filter === "~" ? !!$(".sl-was", r) : r.dataset.voice === filter);
            r.hidden = !(fits && (!word || ($(".sl-source", r).textContent + " " + $("textarea", r).value).toLowerCase().includes(word)));
        });
        picked();
    }
    function picked() {
        const rows = $$(".sl-row", table()), bar = $(".sl-picked", table());
        rows.forEach(r => { if (r.hidden) $(".sl-pick", r).checked = false; r.classList.toggle("picked", $(".sl-pick", r).checked); });
        const chosen = rows.filter(r => r.classList.contains("picked"));
        bar.hidden = !chosen.length;
        $("b", bar).textContent = `Отмечено: ${chosen.length}`;
        $(".sl-assign", bar).replaceChildren(...people().map(p => {
            const b = document.createElement("button");
            b.type = "button"; b.className = "sl-who"; b.dataset.voice = p.voice; b.textContent = p.name; b.style.setProperty("--who", p.color);
            return b;
        }));
        return chosen;
    }
    function renew() {
        const now = table();
        if (!now) return;
        lastPick = null;
        $$("textarea", now).forEach(grow);
        settle(reply());  // what the plugin has refused must not return to the new table
        waiting.forEach(show);
        const choice = $(".sl-filter", now);
        choice.value = filter;
        if (choice.value !== filter) choice.value = filter = "";
        $(".sl-search", now).value = search;
        if (filter || search) sift();
    }

    /* ---- listening ---- */
    function silence() {
        audio.pause();
        const video = $("#ss-video video");
        if (stop && video) { video.pause(); video.removeEventListener("timeupdate", stop); }
        stop = null;
        $$(".sl-row.playing").forEach(r => r.classList.remove("playing"));
        $$(".sl-play.on").forEach(b => { b.classList.remove("on"); b.textContent = b.dataset.face; });
    }
    function play(button) {
        const again = button.classList.contains("on"), r = button.closest(".sl-row");
        silence();
        if (again) return;
        button.dataset.face = button.textContent;
        if (button.dataset.audio) {
            audio.src = button.dataset.audio;
            audio.onended = silence;
            audio.play().catch(() => { silence(); state("Звук не открылся", true); });
        } else {
            const video = $("#ss-video video");
            if (!video) return state("Исходное видео не открыто", true);
            const end = Number(r.dataset.end) + 0.15;
            stop = () => { if (video.currentTime >= end || video.currentTime < Number(r.dataset.start) - 1) silence(); };
            video.currentTime = Math.max(0, Number(r.dataset.start) - 0.1);
            video.play().then(() => video.addEventListener("timeupdate", stop)).catch(silence);
        }
        if (r) r.classList.add("playing");
        button.classList.add("on");
        button.textContent = "■";
    }

    /* ---- the user ---- */
    const inside = event => event.target instanceof Element && table() && table().contains(event.target) ? event.target : null;
    document.addEventListener("click", event => {
        const target = inside(event);
        if (!target) return;
        const button = target.closest("button"), r = target.closest(".sl-row");
        if (target.matches(".sl-pick")) {
            const rows = $$(".sl-row", table()).filter(x => !x.hidden);
            if (event.shiftKey && lastPick && rows.includes(lastPick)) {
                const [a, b] = [rows.indexOf(lastPick), rows.indexOf(r)].sort((x, y) => x - y);
                rows.slice(a, b + 1).forEach(x => { $(".sl-pick", x).checked = target.checked; });
            }
            lastPick = r;
            picked();
            return;
        }
        if (!button) return;
        if (button.closest(".sl-person")) event.preventDefault(); // the name must not take the focus
        if (button.matches(".sl-play")) return play(button);
        if (button.matches(".sl-who")) {
            const keys = r ? [r.dataset.key] : picked().map(x => x.dataset.key);
            if (r && r.dataset.voice === button.dataset.voice) return;
            const action = {type: "voice", keys, voice: button.dataset.voice};
            show(action); change(action);
            if (!r) { $$(".sl-pick", table()).forEach(c => { c.checked = false; }); picked(); }
            return;
        }
        if (button.matches(".sl-unpick")) { $$(".sl-pick", table()).forEach(c => { c.checked = false; }); picked(); return; }
        if (button.matches(".sl-take") || button.matches(".sl-keep")) {
            const key = r.dataset.key;
            if (button.matches(".sl-take")) { const action = {type: "text", key, text: button.textContent}; show(action); change(action); }
            else change({type: "keep", key});
            $(".sl-advice", r).remove();
            if (button.matches(".sl-take") && $(".sl-note", r)) $(".sl-note", r).remove();
            return;
        }
        if (button.matches(".sl-best") || button.matches(".sl-back")) {
            button.disabled = true;
            return change(button.matches(".sl-best") ? {type: "best"} : {type: "back", key: r.dataset.key});
        }
        if (button.matches(".sl-suggest")) {
            const field = box("ss-ask"), go = $("#ss-ask-go") && ($("#ss-ask-go").matches("button") ? $("#ss-ask-go") : $("#ss-ask-go button"));
            if (!field || !go) return;
            if (waiting.length) return state("Сначала сохраню правки. Нажмите ещё раз через секунду.");
            Object.getOwnPropertyDescriptor(Object.getPrototypeOf(field), "value").set.call(field, picked().map(x => x.dataset.key).join(","));
            field.dispatchEvent(new Event("input", {bubbles: true}));
            setTimeout(() => go.click(), 250);
            return;
        }
        if (button.matches(".sl-again")) {
            const take = Number(r.dataset.take) + 1;
            button.disabled = true; button.textContent = "Будет новый дубль";
            change({type: "take", key: r.dataset.key, take});
            return;
        }
        if (button.matches(".sl-add")) {
            const used = people().map(p => p.voice);
            let i = 1;
            while (used.includes(`SPEAKER_${String(i).padStart(2, "0")}`)) i++;
            button.disabled = true;
            change({type: "person", voice: `SPEAKER_${String(i).padStart(2, "0")}`, name: `Персонаж ${i}`});
        }
    });
    document.addEventListener("input", event => {
        const target = inside(event);
        if (!target) return;
        if (target.matches(".sl-target textarea")) { grow(target); change({type: "text", key: target.closest(".sl-row").dataset.key, text: target.value}, 700); }
        if (target.matches(".sl-search")) { search = target.value; sift(); }
    });
    document.addEventListener("change", event => {
        const target = inside(event);
        if (!target) return;
        if (target.matches(".sl-target textarea") && waiting.length) send();
        if (target.matches(".sl-filter")) { filter = target.value; sift(); }
        if (target.matches(".sl-merge") && target.value) {
            const card = target.closest(".sl-person"), into = people().find(p => p.voice === target.value), into_voice = target.value;
            const lines = $(".sl-count", card).textContent, name = $(".sl-name", card).value;
            target.value = "";
            if (!into || !confirm(`Отдать все реплики «${name}» (${lines}) персонажу «${into.name}»? «${name}» исчезнет из списка.`)) return;
            change({type: "merge", voice: card.dataset.voice, into: into_voice});
            return;
        }
        if (target.matches(".sl-whose")) { const action = {type: "voice", keys: [target.closest(".sl-row").dataset.key], voice: target.value}; show(action); change(action); }
        if (target.matches(".sl-name")) {
            const action = {type: "name", voice: target.closest(".sl-person").dataset.voice, name: target.value.trim()};
            if (!action.name) { target.value = target.defaultValue; return; }
            show(action); change(action);
        }
    });
    document.addEventListener("keydown", event => {
        const target = inside(event);
        if (!target || event.key !== "Enter" || event.isComposing) return;
        if (target.matches(".sl-name")) { event.preventDefault(); target.blur(); }
        if (target.matches(".sl-target textarea")) {  // the next line, as in a table
            event.preventDefault();
            const rows = $$(".sl-row", table()).filter(x => !x.hidden), next = rows[rows.indexOf(target.closest(".sl-row")) + (event.shiftKey ? -1 : 1)];
            if (next) $("textarea", next).focus(); else target.blur();
        }
    });
    window.addEventListener("beforeunload", event => { if (waiting.length) { event.preventDefault(); event.returnValue = ""; } });

    /* the plugin replaces the whole table after a finished step */
    setInterval(() => {
        const now = $("#ss-lines");
        if (now && now !== root) {
            root = now;
            new MutationObserver(() => { if (table() && !table().ssSeen) { table().ssSeen = true; silence(); renew(); } }).observe(now, {childList: true, subtree: true});
            if (table()) { table().ssSeen = true; renew(); }
        }
    }, 700);
})();
