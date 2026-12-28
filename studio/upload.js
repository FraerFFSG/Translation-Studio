
/* Translation Studio: the browser labels a file by its name and Gradio drops what is not labelled as video, often without a word. */
(function () {
    if (window.ssUploadReady) return;
    window.ssUploadReady = true;
    const known = new Set("__EXTENSIONS__".split(" "));
    const unfinished = new Set(["fdmdownload", "crdownload", "part", "download", "!ut", "aria2", "tmp"]);
    const sound = new Set(["m4a", "mp3", "aac", "wav", "flac", "ogg", "opus", "wma", "ac3", "mka"]);
    const box = node => node instanceof Element ? node.closest("#ss-video") : null;
    const ending = file => file.name.split(".").pop().toLowerCase();

    function say(text) {
        document.querySelectorAll(".ss-js-note").forEach(old => old.remove());
        const place = document.querySelector("#ss-import");
        if (!text || !place) return;
        const note = document.createElement("div");
        note.className = "ss-panel bad ss-js-note";
        const head = document.createElement("div"), body = document.createElement("p");
        head.className = "ss-head"; body.className = "ss-text";
        head.innerHTML = "<b>Видео не открыто</b>"; body.textContent = text;
        note.append(head, body);
        place.append(note);
    }

    function refusal(file) {
        const type = ending(file);
        if (unfinished.has(type)) return `«${file.name}» ещё скачивается. Дождитесь конца загрузки: имя файла станет обычным, без «.${type}».`;
        if (sound.has(type) || file.type.startsWith("audio/")) return `«${file.name}» — это только звук. Если видео ещё скачивается, дождитесь, пока программа загрузки склеит его со звуком.`;
        return `«${file.name}» не похож на видео. Подойдут MP4, MKV, AVI, MOV, WebM, WMV, FLV, TS, M2TS, MPG, VOB, 3GP и другие.`;
    }

    /* null: nothing to change; otherwise the files with a label Gradio accepts */
    function relabel(files) {
        if (!files.length || files.every(f => f.type.startsWith("video/") && known.has(ending(f)))) return null;
        return files.filter(f => known.has(ending(f)) || f.type.startsWith("video/"))
                    .map(f => f.type.startsWith("video/") ? f : new File([f], f.name, {type: "video/mp4", lastModified: f.lastModified}));
    }

    function feed(input, files) {
        const list = new DataTransfer();
        files.forEach(f => list.items.add(f));
        input.files = list.files;
        const event = new Event("change", {bubbles: true});
        event.ssChecked = true;
        input.dispatchEvent(event);
    }

    document.addEventListener("pointerdown", event => {
        const area = box(event.target);
        if (area) area.querySelectorAll("input[type=file]").forEach(i => { i.accept = "video/*," + [...known].map(e => "." + e).join(","); });
    }, true);

    document.addEventListener("change", event => {
        const input = event.target;
        if (event.ssChecked || !box(input) || input.type !== "file") return;
        say("");
        const files = [...input.files], good = relabel(files);
        if (good === null) return;
        event.stopImmediatePropagation();
        if (good.length) feed(input, good);
        else { say(refusal(files[0])); input.value = ""; }
    }, true);

    document.addEventListener("drop", event => {
        const area = box(event.target), data = event.dataTransfer;
        if (!area || !data || !data.files.length || data.types.includes("application/x-wangp-gallery-media")) return;
        say("");
        const files = [...data.files], good = relabel(files), input = area.querySelector("input[type=file]");
        if (good === null || !input) return;
        event.preventDefault();
        event.stopImmediatePropagation();
        event.target.dispatchEvent(new DragEvent("dragleave", {bubbles: true}));
        if (good.length) feed(input, good);
        else say(refusal(files[0]));
    }, true);
})();
