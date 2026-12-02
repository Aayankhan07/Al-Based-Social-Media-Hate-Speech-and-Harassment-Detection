import type { Decision } from "@/lib/types";

export default function DecisionBadge({ decision }: { decision: Decision }) {
  return (
    <span className={`badge action-${decision.action}`} title={`category ${decision.category}, clause ${decision.policy_clause}`}>
      {decision.action}
      {decision.category !== "none" ? ` · ${decision.category}` : ""}
    </span>
  );
}
