/**
 * obsidian_studio.js — Lone-Wolf Obsidian Black + Deep Violet + Blood Crimson UI styling
 * for ComfyUI-ObsidianImage nodes.
 */
import { app } from "../../scripts/app.js";

const OBSIDIAN_PREFIX = "Obsidian";

const PALETTE = {
    studio: { color: "#1d1033", bgcolor: "#0b0912" },
    fusion: { color: "#2b0d24", bgcolor: "#0d0810" },
    inpaint: { color: "#1f1238", bgcolor: "#0c0a14" },
    guidance: { color: "#18102b", bgcolor: "#09080f" },
};

function _pickTheme(nodeClass) {
    if (nodeClass.includes("Studio")) return PALETTE.studio;
    if (nodeClass.includes("Seamless") || nodeClass.includes("Harmonize") || nodeClass.includes("Relight") || nodeClass.includes("LookDev")) return PALETTE.fusion;
    if (nodeClass.includes("LanPaint") || nodeClass.includes("Inpaint") || nodeClass.includes("Forbidden")) return PALETTE.inpaint;
    return PALETTE.guidance;
}

app.registerExtension({
    name: "C2C.ObsidianImage.Theme",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (!nodeData?.name || !nodeData.name.startsWith(OBSIDIAN_PREFIX)) return;
        const theme = _pickTheme(nodeData.name);
        const origCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const r = origCreated ? origCreated.apply(this, arguments) : undefined;
            if (!this.color) this.color = theme.color;
            if (!this.bgcolor) this.bgcolor = theme.bgcolor;
            return r;
        };
    },
});
