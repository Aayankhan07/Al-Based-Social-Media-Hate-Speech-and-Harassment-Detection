/**
 * Publish the label definitions from labels.ts to the labeler account's service record.
 *
 *   LABELER_IDENTIFIER=labeler.example.org LABELER_PASSWORD=... npm run declare-labels
 *   npm run declare-labels -- --print     # show what would be published, no login
 *
 * Use the account password (not an app password) because the service record is written
 * through the PDS on the account's behalf. Run it once after `npm run setup`, and again
 * whenever labels.ts changes.
 */
import "dotenv/config";
import { declareLabeler } from "@skyware/labeler/scripts";
import { LABEL_DEFINITIONS, assertSafeDefinitions } from "./labels.js";

async function main(): Promise<void> {
  assertSafeDefinitions();
  if (process.argv.includes("--print")) {
    console.log(JSON.stringify(LABEL_DEFINITIONS, null, 2));
    return;
  }
  const identifier = process.env.LABELER_IDENTIFIER;
  const password = process.env.LABELER_PASSWORD;
  if (!identifier || !password) {
    console.error("Set LABELER_IDENTIFIER and LABELER_PASSWORD (see .env.example), or pass --print.");
    process.exit(1);
  }
  await declareLabeler({ identifier, password, pds: process.env.LABELER_PDS }, LABEL_DEFINITIONS, true);
  console.log(`declared ${LABEL_DEFINITIONS.length} labels: ${LABEL_DEFINITIONS.map((d) => d.identifier).join(", ")}`);
}

main().catch((err) => {
  console.error("declare-labels failed", err);
  process.exit(1);
});
