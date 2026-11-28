import type React from "react"
import { useMemo } from "react"
import { cn } from "@/lib/utils"
import type { TimelineEvent, TimelineEventKind } from "../../utils/timelineEvents"

const KIND_STYLES: Record<TimelineEventKind, string> = {
	task: "bg-zinc-300",
	user: "bg-sky-400",
	model: "bg-violet-400",
	plan: "bg-amber-400",
	act: "bg-emerald-400",
	supervisor: "bg-teal-300",
	done: "bg-lime-300",
	error: "bg-red-400",
}

interface ConversationTimelineProps {
	events: TimelineEvent[]
	/** Number of rendered rows; used to place markers proportionally along the rail. */
	totalRows: number
	/** Index of the first row currently visible in the list. */
	topIndex: number
	onJump: (event: TimelineEvent) => void
}

/**
 * Vertical rail on the right edge of the chat with one clickable marker per important event
 * (model change, plan/act switch, supervisor verdict, ...) plus previous/next buttons.
 */
export const ConversationTimeline: React.FC<ConversationTimelineProps> = ({ events, totalRows, topIndex, onJump }) => {
	const activeKey = useMemo(() => {
		let current: TimelineEvent | undefined
		for (const event of events) {
			if (event.groupIndex <= topIndex) {
				current = event
			} else {
				break
			}
		}
		return current?.key
	}, [events, topIndex])

	const previous = useMemo(() => [...events].reverse().find((e) => e.groupIndex < topIndex), [events, topIndex])
	const next = useMemo(() => events.find((e) => e.groupIndex > topIndex), [events, topIndex])

	if (events.length < 2) {
		return null
	}

	const span = Math.max(1, totalRows - 1)

	return (
		<div
			aria-label="Conversation timeline"
			className="absolute right-1 top-12 bottom-3 z-20 flex w-4 flex-col items-center gap-1 pointer-events-none"
			data-testid="conversation-timeline">
			<button
				aria-label="Previous event"
				className="pointer-events-auto h-4 w-4 text-[10px] leading-none text-white/50 hover:text-white disabled:opacity-20"
				disabled={!previous}
				onClick={() => previous && onJump(previous)}
				title={previous ? `Previous: ${previous.label}` : "No previous event"}
				type="button">
				▲
			</button>
			<div className="relative grow w-full">
				<div className="absolute left-1/2 top-0 bottom-0 w-px -translate-x-1/2 bg-white/10" />
				{events.map((event) => (
					<button
						aria-label={event.label}
						className={cn(
							"pointer-events-auto absolute left-1/2 -translate-x-1/2 -translate-y-1/2 rounded-full transition-all hover:scale-150",
							KIND_STYLES[event.kind],
							event.key === activeKey ? "size-2.5 ring-2 ring-white/70" : "size-1.5 opacity-80",
						)}
						key={event.key}
						onClick={() => onJump(event)}
						style={{ top: `${(event.groupIndex / span) * 100}%` }}
						title={event.label}
						type="button"
					/>
				))}
			</div>
			<button
				aria-label="Next event"
				className="pointer-events-auto h-4 w-4 text-[10px] leading-none text-white/50 hover:text-white disabled:opacity-20"
				disabled={!next}
				onClick={() => next && onJump(next)}
				title={next ? `Next: ${next.label}` : "No next event"}
				type="button">
				▼
			</button>
		</div>
	)
}
