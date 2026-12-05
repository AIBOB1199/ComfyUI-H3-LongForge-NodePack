// Optional, revision-scoped first frames. Never part of serialized scene data.
export function createSceneThumbnails({fetchPage, changed, stale = () => {}}) {
    let generation = 0, signature = null, abort = null, disposed = false;
    const entries = new Map();
    const current = serial => !disposed && serial === generation;
    async function load(project, revision, count, serial, signal) {
        let start = 0;
        try {
            while (start < count && current(serial)) {
                const data = await fetchPage({project, revision, start, limit:24}, signal);
                if (!current(serial)) return;
                if (data.unavailable === true) return;
                if (data.revision !== revision) { stale(); return; }
                if (!Array.isArray(data.scenes) || data.scenes.length > 24 ||
                    !Number.isInteger(data.next) || data.next <= start || data.next > count ||
                    typeof data.done !== 'boolean') return;
                for (const row of data.scenes) {
                    if (!Number.isInteger(row?.scene) || row.scene <= start || row.scene > data.next ||
                        typeof row.take !== 'string') continue;
                    const image = row.image;
                    if (image && ['output','temp'].includes(image.type) && typeof image.file === 'string')
                        entries.set(row.scene, {take:row.take, image});
                }
                changed();
                if (data.done) return;
                start = data.next;
            }
        } catch (error) {
            if (current(serial) && !signal.aborted && /film changed/i.test(String(error))) stale();
            // Optional images failing must not disable drafting or generation.
        }
    }
    return {
        get: index => entries.get(index),
        setHead(project, head, force = false) {
            if (disposed) return;
            const revision = head?.revision ?? null, count = Number(head?.cursor || 0);
            const key = JSON.stringify([project, revision, count]);
            if (!force && signature === key) return;
            signature = key; generation++; abort?.abort(); entries.clear(); changed();
            if (!revision || !Number.isInteger(count) || count <= 0) return;
            abort = new AbortController();
            void load(project, revision, count, generation, abort.signal);
        },
        dispose() { disposed = true; generation++; abort?.abort(); entries.clear(); },
    };
}
