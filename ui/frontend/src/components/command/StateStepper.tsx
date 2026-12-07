import { ArrowsLeftRight, Check, ShieldWarning } from "@phosphor-icons/react";
import { mapStateToStepIndex, PIPELINE_STEPS } from "../../lib/format";
import type { RunStatus } from "../../types/api";

interface StateStepperProps {
  status: RunStatus;
}

export function StateStepper({ status }: StateStepperProps) {
  const activeIdx = mapStateToStepIndex(status.state, status.running);

  return (
    <section className="rounded-[6px] border border-[#232933] bg-[#111419] px-4 py-3">
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="text-xs font-semibold text-[#F1F5F9]">Pipeline State</span>
          <span className="rounded-[3px] border border-[#232933] bg-[#0B0D10] px-1.5 py-0.5 font-mono text-[10px] font-medium uppercase tracking-wider text-[#94A3B8]">
            {status.state || "IDLE"}
          </span>
          {status.exit_code !== null && !status.running && (
            <span
              className={`rounded-[3px] border px-1.5 py-0.5 font-mono text-[10px] tabular-nums ${
                status.exit_code === 0
                  ? "border-[#22C55E]/30 bg-[#22C55E]/10 text-[#22C55E]"
                  : "border-[#EF4444]/35 bg-[#EF4444]/10 text-[#EF4444]"
              }`}
            >
              EXIT {status.exit_code}
            </span>
          )}
        </div>

        {/* Live tactical badges */}
        <div className="flex flex-wrap items-center gap-2">
          {status.banner_detected && (
            <span className="inline-flex items-center gap-1 rounded-[4px] border border-[#F59E0B]/45 bg-[#F59E0B]/12 px-2 py-0.5 font-mono text-[10px] font-semibold tracking-wide text-[#F59E0B]">
              <ShieldWarning size={13} weight="duotone" />
              BANNER GUARD TRIGGERED
            </span>
          )}
          {status.last_swap_summary && (
            <span
              className="inline-flex max-w-[260px] items-center gap-1 truncate rounded-[4px] border border-[#38BDF8]/35 bg-[#38BDF8]/10 px-2 py-0.5 font-mono text-[10px] font-medium text-[#38BDF8]"
              title={status.last_swap_summary}
            >
              <ArrowsLeftRight size={12} weight="regular" className="shrink-0" />
              <span className="truncate">SWAP: {status.last_swap_summary}</span>
            </span>
          )}
        </div>
      </div>

      {/* 7-step horizontal bar */}
      <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-4 md:grid-cols-7">
        {PIPELINE_STEPS.map((step, idx) => {
          const isCompleted = activeIdx > idx;
          const isCurrent = activeIdx === idx;
          const activeAccent = status.live
            ? "border-[#EF4444]/60 bg-[#EF4444]/12 text-[#FCA5A5]"
            : "border-[#D9A441]/60 bg-[#D9A441]/12 text-[#D9A441]";

          return (
            <div
              key={step.id}
              className={`flex items-center gap-1.5 rounded-[4px] border px-2 py-1.5 transition-colors ${
                isCurrent
                  ? activeAccent
                  : isCompleted
                    ? "border-[#22C55E]/30 bg-[#22C55E]/8 text-[#22C55E]"
                    : "border-[#232933] bg-[#0B0D10] text-[#64748B]"
              }`}
            >
              <span
                className={`flex h-4 w-4 shrink-0 items-center justify-center rounded-[2px] font-mono text-[10px] font-semibold tabular-nums ${
                  isCurrent
                    ? status.live
                      ? "bg-[#EF4444] text-white"
                      : "bg-[#D9A441] text-[#0B0D10]"
                    : isCompleted
                      ? "bg-[#22C55E]/20 text-[#22C55E]"
                      : "bg-[#171B22] text-[#64748B]"
                }`}
              >
                {isCompleted ? <Check size={10} weight="bold" /> : idx + 1}
              </span>
              <span className="truncate font-mono text-[10px] font-semibold tracking-wide">
                {step.label}
              </span>
            </div>
          );
        })}
      </div>
    </section>
  );
}
