// Serve phase-rs's browser client with Scry in the AI seat (run by scripts/play_scry.sh).
//
//   node ui/serve.mjs [--port 5173] [--scry http://127.0.0.1:8765]
//
// This is the client's own Vite dev server and config plus one plugin that, as modules are served:
//   - provides ui/scry-bridge.js as the module "virtual:scry-bridge", and
//   - rewrites three lines of the client's AI controller so the AI seat's moves come from the bridge.
// engine/phase is a pinned submodule and stays untouched. If phase-rs changes those lines, the server stops
// with a message saying which one it could not find.

import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const client = path.resolve(here, "../engine/phase/client");
const bridge = path.join(here, "scry-bridge.js");

function option(name, fallback) {
  const at = process.argv.indexOf(`--${name}`);
  return at > 0 ? process.argv[at + 1] : fallback;
}
const port = Number(option("port", "5173"));
const scry = option("scry", "http://127.0.0.1:8765");

const VIRTUAL = "virtual:scry-bridge";
const RESOLVED = "\0scry-bridge.js";
const CONTROLLER = "/src/game/controllers/aiController.ts";

// [what the line is, the client's text, ours]
const EDITS = [
  [
    "the dispatch import",
    'import { dispatchAiActionProposal } from "../dispatch";',
    'import { dispatchAiActionProposal, dispatchAction } from "../dispatch";\n'
      + `import { scryPropose, scrySubmit } from "${VIRTUAL}";`,
  ],
  [
    "the built-in AI's proposal",
    "const heuristicProposal = (): Promise<AiActionProposal | null> =>\n"
      + "      Promise.resolve().then(() => getProposal.call(adapter, difficulty, playerId));",
    "const builtinProposal = (): Promise<AiActionProposal | null> =>\n"
      + "      Promise.resolve().then(() => getProposal.call(adapter, difficulty, playerId));\n"
      + "    const heuristicProposal = (): Promise<AiActionProposal | null> =>\n"
      + "      scryPropose({ adapter, playerId, waitingFor: scheduledWaitingFor,\n"
      + "        tactical: useTacticalFallback, builtin: builtinProposal });",
  ],
  [
    "the proposal's submission",
    "const submission = await dispatchAiActionProposal(proposal);",
    "const submission = await scrySubmit(proposal, dispatchAction, dispatchAiActionProposal);",
  ],
];

function scryPlugin() {
  return {
    name: "scry-bridge",
    enforce: "pre",
    resolveId(id) {
      return id === VIRTUAL ? RESOLVED : null;
    },
    load(id) {
      if (id !== RESOLVED) return null;
      this.addWatchFile(bridge);
      return readFileSync(bridge, "utf8");
    },
    transform(code, id) {
      if (!id.split("?")[0].replaceAll("\\", "/").endsWith(CONTROLLER)) return null;
      let out = code.replaceAll("\r\n", "\n");
      for (const [what, theirs, ours] of EDITS) {
        if (!out.includes(theirs)) {
          throw new Error(`scry-bridge: ${what} in ${CONTROLLER} isn't where it was at the pinned phase-rs commit`);
        }
        out = out.replace(theirs, () => ours);
      }
      return { code: out, map: null };
    },
  };
}

// Vite comes from the client's own node_modules; this file lives outside that package.
const require = createRequire(path.join(client, "package.json"));
const vite = await import(pathToFileURL(require.resolve("vite")).href);

process.chdir(client);
const server = await vite.createServer({
  root: client,
  configFile: path.join(client, "vite.config.ts"),
  plugins: [scryPlugin()],
  server: {
    port,
    // "^/scry/" and not "/scry": the client's own /scryfall-data.json (card images) starts with that too.
    proxy: { "^/scry/": { target: scry, changeOrigin: true, rewrite: (p) => p.replace(/^\/scry/, "") } },
  },
});
await server.listen();
server.printUrls();
console.log(`  Scry's moves come from ${scry} (scripts/play_server.py)`);
