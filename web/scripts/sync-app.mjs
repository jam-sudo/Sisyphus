import { rmSync, mkdirSync, cpSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";

const here = dirname(fileURLToPath(import.meta.url));
const dist = resolve(here, "../dist");
const app = resolve(here, "../../app");

if (!existsSync(dist)) {
  console.error("web/dist not found — run `npm run build` first.");
  process.exit(1);
}
rmSync(app, { recursive: true, force: true });
mkdirSync(app, { recursive: true });
cpSync(dist, app, { recursive: true });
console.log(`synced ${dist} -> ${app}`);
const entry = readFileSync(resolve(app, "index.html"), "utf8")
  .replaceAll('="./assets/', '="./app/assets/')
  .replace('="./favicon.svg"', '="./app/favicon.svg"')
  .replace('id="root"', 'id="root" data-assets="./app/"');
writeFileSync(resolve(app, "../index.html"), entry);
