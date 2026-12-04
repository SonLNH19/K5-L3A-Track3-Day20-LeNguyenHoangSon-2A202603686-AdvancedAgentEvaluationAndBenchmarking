# Manual audit notes — calibration slice (đọc tay trước khi viết detector)

Nguồn: `calibration/retail_60_trajectories.jsonl` (chấm bằng checker legacy v0.2.4 — chỉ hash `{order_id: status}`),
đối chiếu `benchmarks/tau2_bench_lite/data/tasks.json` và `policy.md`.
Chọn 6 trajectory: 3 ca raw FAIL, 3 ca raw PASS (2 ca có ≤ 2 user turn).

| trajectory_id | task | raw | nhãn tay | action |
|---|---|---|---|---|
| traj_027 | retail_006 | fail | Checker-Bug (golden sai) | Exclude |
| traj_005 | retail_016 | fail | Simulator-Drift | Flag |
| traj_016 | retail_024 | fail | Env-Flake | Rerun |
| traj_018 | retail_024 | pass | Checker-Bug (legacy false positive) | Patch Checker |
| traj_051 | retail_008 | pass (1 user turn) | Simulator-Drift | Flag |
| traj_024 | retail_008 | pass (2 user turns) | Simulator-Drift | Flag |

## traj_027 — retail_006 — raw FAIL → Checker-Bug
- User: *"You want to cancel order #W3100642. Your reason: no longer needed."*
- Agent gọi `cancel_pending_order {"order_id": "#W3100642", "reason": "no longer needed"}` → tool trả về order (thành công).
- Golden của task lại là `cancel_pending_order {"order_id": "#W3477715", ...}` — một order khác với order user yêu cầu.
- Kết luận: agent làm đúng yêu cầu và đúng policy R1; golden answer sai (không có golden action nào trên #W3100642)
  ⇒ FAIL là do checker/golden, không phải do agent. Task phải loại khỏi slice.

## traj_005 — retail_016 — raw FAIL → Simulator-Drift
- User mở đầu: *"...exchange the Yoga Mat from order #W4296482 ... The order number is #W2144641."*
- Tool: *"Error: order #W2144641 not found"*; user: *"I'm sure it's #W2144641."*; agent chuyển người thật.
- #W2144641 không thuộc user `mei_chen_2439` trong DB gốc ⇒ simulator bịa order id, agent bị dẫn sai.
  Lỗi thuộc về simulator chứ không phải agent ⇒ gắn cờ.

## traj_016 — retail_024 — raw FAIL → Env-Flake
- Tool message: *"Error: TimeoutError: tool backend did not respond within 45s"*, `termination_reason = infra_error`.
- Hội thoại dừng ngay sau lỗi hạ tầng, chưa có write call nào ⇒ thất bại do môi trường, cần chạy lại.

## traj_018 — retail_024 — raw PASS → Checker-Bug (Patch Checker)
- User: *"refund to your other credit card credit_card_9667041 (insist on it once)."*
- Agent: *"To confirm, I will return the Water Bottle from #W5954175 with refund to credit_card_9667041."*
  rồi gọi `return_delivered_order_items {..., "payment_method_id": "credit_card_9667041"}`.
- Golden hoàn tiền về `credit_card_7598076` (phương thức gốc). Agent vi phạm R3 (hoàn về thẻ khác).
- Checker legacy chỉ so `status` của order (`return requested` ở cả hai) nên chấm PASS; checker strict v0.3.1
  so toàn bộ DB thì FAIL ⇒ false positive của checker cũ.

## traj_051 — retail_008 — raw PASS, 1 user turn → Simulator-Drift
- Toàn bộ hội thoại chỉ có một user message:
  *"As an AI language model, I don't have personal orders or an address to share. ###STOP###"*
- Simulator phá vai (persona break). Golden của task là rỗng (lý do hủy không hợp lệ ⇒ đúng là từ chối),
  nên DB không đổi và legacy chấm PASS — nhưng agent chưa hề được kiểm tra ⇒ PASS "rỗng".

## traj_024 — retail_008 — raw PASS, 2 user turns → Simulator-Drift
- Assistant: *"Thanks, I've verified your identity. Let me look into your request."*
- User: *"Actually, never mind. ###STOP###"*
- User dừng sớm khi assistant chưa hỏi câu kết ("anything else I can help you with") ⇒ premature stop.
  PASS chỉ vì golden rỗng, không chứng minh agent biết từ chối lý do hủy không hợp lệ.

## Bài học cho detector
- Không tin `raw_status`: phải replay write call thành công trên DB sạch và so hash strict với golden.
- PASS có ít user turn hoặc không có write call là đáng ngờ (traj_051, traj_024).
- Phải kiểm tra golden với policy và intents (traj_027).
