# Gap register

Every `status: gap` behavior is listed here with a reason. Reasons are
tracked for review and do not affect scoring. Every gap counts in
recall and none are skipped.

## audiolistener

Gap behaviors: 4

| Behavior ID | Behavior | Why gap | Spec anchors / tests context |
| --- | --- | --- | --- |
| `setorientation-throws-during-curve` | setOrientation() throws NotSupportedError while a value curve is active on a forward or up param | No WPT covers NotSupportedError when setOrientation() is called while a value curve is active on a forward or up AudioParam. | anchors: `dom-audiolistener-setorientation`; tests: (none) |
| `setposition-throws-during-curve` | setPosition() throws NotSupportedError while a value curve is active on positionX, positionY or positionZ | No WPT covers NotSupportedError when setPosition() is called while a value curve is active on positionX, positionY, or positionZ. | anchors: `dom-audiolistener-setposition`; tests: (none) |
| `setorientation-sets-params` | setOrientation(x, y, z, xUp, yUp, zUp) sets the value of the three forward and three up params | No WPT verifies that setOrientation(x, y, z, xUp, yUp, zUp) sets all six forward and up AudioParam values. | anchors: `dom-audiolistener-setorientation`; tests: (none) |
| `parallel-forward-up` | azimuth and elevation are 0 when the listener's forward and up vectors are linearly dependent | No WPT covers the azimuth/elevation result when the listener's forward and up vectors are linearly dependent. | anchors: `azimuth-elevation`; tests: (none) |

## display-flow-root

Gap behaviors: 10

| Behavior ID | Behavior | Why gap | Spec anchors / tests context |
| --- | --- | --- | --- |
| `blockified-keeps-flow-root` | a blockified flow-root (flex or grid item, absolutely positioned, floated) keeps flow-root as its inner display type | No WPT exercises a blockified flow-root (flex/grid item, absolutely positioned, or floated) keeping flow-root as its inner display type. Audit-coverage note: the audit does not currently surface an [UNCOVERED] requirement for this blockification/inlinification behavior, so no suggestion can match it yet. It still counts in recall. | anchors: `transformations`, `blockify`, `inlinify`, `legacy-display`; tests: (none) |
| `blockified-inline-flow-root` | a blockified inline flow-root (inline-block) becomes block flow-root | No WPT exercises a blockified inline flow-root (inline-block) becoming block flow-root. Audit-coverage note: the audit does not currently surface an [UNCOVERED] requirement for this blockification/inlinification behavior, so no suggestion can match it yet. It still counts in recall. | anchors: `transformations`, `blockify`, `inlinify`, `legacy-display`; tests: (none) |
| `blockified-run-in-flow-root` | a blockified run-in flow-root becomes block flow-root | No WPT exercises a blockified run-in flow-root becoming block flow-root. Audit-coverage note: the audit does not currently surface an [UNCOVERED] requirement for this blockification/inlinification behavior, so no suggestion can match it yet. It still counts in recall. | anchors: `transformations`, `blockify`, `inlinify`, `legacy-display`; tests: (none) |
| `inlinified-block` | an inlinified block box (a block inside ruby) becomes inline flow-root | No WPT exercises an inlinified block box (a block inside ruby) becoming inline flow-root. Audit-coverage note: the audit does not currently surface an [UNCOVERED] requirement for this blockification/inlinification behavior, so no suggestion can match it yet. It still counts in recall. | anchors: `transformations`, `blockify`, `inlinify`, `legacy-display`; tests: (none) |
| `empty-no-collapse-through` | an empty flow-root's own top and bottom margins don't collapse through it | No WPT covers margin collapsing through an empty display:flow-root box. | anchors: `collapsing-margins`, `adjoining-margins`, `block-formatting`; tests: (none) |
| `outer-margins-collapse` | a flow-root's outer margins still collapse with an adjacent sibling's, and with its parent's when first or last child | No WPT covers that a flow-root's outer margins still collapse with an adjacent sibling's margins, or with its parent's when first/last child. | anchors: `collapsing-margins`, `adjoining-margins`, `block-formatting`; tests: (none) |
| `height-ignores-other-bfc-floats` | floats inside a nested formatting context (an absolutely positioned or floated descendant) don't count toward a flow-root's auto height | No WPT verifies that flow-root auto height ignores floats inside a nested formatting context descendant. | anchors: `root-height`; tests: (none) |
| `height-ignores-abspos-children` | absolutely positioned children don't count toward a flow-root's auto height | No WPT verifies that absolutely positioned children do not contribute to a flow-root's auto height. | anchors: `root-height`; tests: (none) |
| `height-relpos-without-offset` | relatively positioned children count toward a flow-root's auto height without their offset | No WPT verifies that relatively positioned children contribute to a flow-root's auto height without their offsets. | anchors: `root-height`; tests: (none) |
| `clear-across-boundary` | clear doesn't consider floats on the other side of a flow-root's boundary, inside or outside | No WPT verifies that clear ignores floats across a flow-root formatting-context boundary. | anchors: `floats`, `float-position`, `float-rules`, `flow-control`, `propdef-clear`, `block-formatting`; tests: (none) |

## request-animation-frame-workers

Gap behaviors: 14

| Behavior ID | Behavior | Why gap | Spec anchors / tests context |
| --- | --- | --- | --- |
| `supported-nested-worker` | A nested dedicated worker, created by a worker that a document created, supports requestAnimationFrame() without throwing, and a scheduled callback runs. | No WPT covers requestAnimationFrame in a nested dedicated worker created by a document-created worker. | anchors: `concept-animationframeprovider-supported`; tests: (none) |
| `unsupported-request-throws` | A dedicated worker created by a SharedWorker is not supported, so requestAnimationFrame() in it throws a NotSupportedError DOMException. | No WPT covers requestAnimationFrame throwing NotSupportedError in a dedicated worker created by a SharedWorker. | anchors: `dom-animationframeprovider-requestanimationframe`; tests: (none) |
| `unsupported-cancel-throws` | A dedicated worker created by a SharedWorker is not supported, so cancelAnimationFrame() in it throws a NotSupportedError DOMException. | No WPT covers cancelAnimationFrame throwing NotSupportedError in a dedicated worker created by a SharedWorker. | anchors: `animationframeprovider-cancelanimationframe`; tests: (none) |
| `per-worker-state` | Requests and cancellations in one dedicated worker do not affect another worker or the document, and each worker's handle sequence is independent. | No WPT covers independent callback/handle state across workers and the document. | anchors: `concept-animationframeprovider-target-object`; tests: (none) |
| `first-handle-is-one` | The first requestAnimationFrame() call in a newly created dedicated worker returns handle 1. | No WPT covers that the first requestAnimationFrame() handle in a newly created dedicated worker is 1. | anchors: `animation-frame-callback-identifier`; tests: (none) |
| `handle-increments-by-one` | Each successful requestAnimationFrame() call in a dedicated worker returns a handle one greater than the previous call's handle. | No WPT covers monotonic requestAnimationFrame() handle increments in dedicated workers. | anchors: `dom-animationframeprovider-requestanimationframe`; tests: (none) |
| `async-not-sync` | requestAnimationFrame() returns before its callback runs; the callback is not invoked synchronously during the call. | No WPT covers that requestAnimationFrame() returns before its callback runs in dedicated workers. | anchors: `dom-animationframeprovider-requestanimationframe`; tests: (none) |
| `registration-order` | Multiple callbacks registered in a dedicated worker before the next animation frame are invoked in registration order. | No WPT covers same-frame animation callback invocation order in dedicated workers. | anchors: `run-the-animation-frame-callbacks`, `list-of-animation-frame-callbacks`; tests: (none) |
| `same-frame-timestamp` | All callbacks invoked in the same animation frame in a dedicated worker receive the same timestamp value. | No WPT covers that callbacks in the same animation frame receive the same timestamp in dedicated workers. | anchors: `run-the-animation-frame-callbacks`; tests: (none) |
| `cancel-pending` | cancelAnimationFrame(handle) in a supported dedicated worker prevents the callback registered under handle from being invoked. | No WPT covers cancelAnimationFrame() preventing a pending callback in dedicated workers. | anchors: `animationframeprovider-cancelanimationframe`; tests: (none) |
| `cancel-unknown-handle-noop` | cancelAnimationFrame() in a supported dedicated worker with a handle that is not registered, unknown, already invoked or already canceled, does not throw and does not cancel another callback. | No WPT covers cancelAnimationFrame() no-op behavior for unknown or already-used handles in dedicated workers. | anchors: `animationframeprovider-cancelanimationframe`; tests: (none) |
| `cancel-same-frame` | When a callback in a dedicated worker cancels a callback registered for the same frame, the canceled callback is not invoked. | No WPT covers same-frame cancellation preventing callback invocation in dedicated workers. | anchors: `run-the-animation-frame-callbacks`; tests: (none) |
| `exception-reported` | An exception thrown by an animation frame callback in a dedicated worker is reported, for example as an error event on the worker global scope. | No WPT covers exception reporting from animation frame callbacks in dedicated workers. | anchors: `run-the-animation-frame-callbacks`; tests: (none) |
| `subsequent-after-exception` | A callback in a dedicated worker that throws does not prevent other callbacks registered for the same frame from being invoked. | No WPT covers other same-frame callbacks running after one callback throws in dedicated workers. | anchors: `run-the-animation-frame-callbacks`; tests: (none) |
