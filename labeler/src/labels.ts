/**
 * Label definitions published in the labeler's service record (policy/policy.md section 10).
 *
 * Label values are the policy categories. Every definition has `defaultSetting: "warn"`;
 * subscribers can raise a label to `hide` or lower it to `ignore` themselves, but the
 * labeler never hides by default and never emits `!takedown` or any other global label
 * (FR-25). Changing these definitions takes up to six hours to reach the official client,
 * which caches service records, so edits are planned rather than hot-fixed.
 *
 * Keep LABEL_VALUES in step with `src/hhd/actions/labels.py`.
 */

export interface LabelDefinition {
  identifier: string;
  severity: "alert" | "inform" | "none";
  blurs: "content" | "media" | "none";
  defaultSetting: "warn" | "hide" | "ignore";
  adultOnly: boolean;
  locales: { lang: string; name: string; description: string }[];
}

const NOTE =
  " Labels from this service are automated and experimental, produced by a university research project. " +
  "Every label can be appealed; a reviewer who did not make the original decision answers within seven days, " +
  "and a wrong label is withdrawn.";

export const LABEL_DEFINITIONS: LabelDefinition[] = [
  {
    identifier: "hate-speech",
    severity: "alert",
    blurs: "content",
    defaultSetting: "warn",
    adultOnly: false,
    locales: [
      {
        lang: "en",
        name: "Hate speech",
        description: "Attacks or dehumanises people because of a protected attribute (policy clauses H1 to H5)." + NOTE,
      },
    ],
  },
  {
    identifier: "harassment",
    severity: "alert",
    blurs: "content",
    defaultSetting: "warn",
    adultOnly: false,
    locales: [
      {
        lang: "en",
        name: "Harassment",
        description: "Targets an identifiable person with insults, threats or unwanted sexual content (clauses R1 to R4)." + NOTE,
      },
    ],
  },
  {
    identifier: "pile-on",
    severity: "inform",
    blurs: "none",
    defaultSetting: "warn",
    adultOnly: false,
    locales: [
      {
        lang: "en",
        name: "Part of a pile-on",
        description:
          "One of many hostile replies aimed at the same person in a short window (clause R5), confirmed by a reviewer." +
          NOTE,
      },
    ],
  },
  {
    identifier: "repeat-targeting",
    severity: "inform",
    blurs: "none",
    defaultSetting: "warn",
    adultOnly: false,
    locales: [
      {
        lang: "en",
        name: "Repeated targeting",
        description:
          "Part of a pattern of hostile replies to the same person across several days (clause R6), confirmed by a reviewer." +
          NOTE,
      },
    ],
  },
];

export const LABEL_VALUES: readonly string[] = LABEL_DEFINITIONS.map((d) => d.identifier);

/** Throws if a definition would hide by default or use a reserved global value. */
export function assertSafeDefinitions(defs: LabelDefinition[] = LABEL_DEFINITIONS): void {
  for (const d of defs) {
    if (d.defaultSetting !== "warn") throw new Error(`label ${d.identifier} must default to warn`);
    if (d.identifier.startsWith("!")) throw new Error(`label ${d.identifier} is a reserved global value`);
    if (!/^[a-z-]+$/.test(d.identifier)) throw new Error(`label ${d.identifier} must match [a-z-]+`);
  }
}
