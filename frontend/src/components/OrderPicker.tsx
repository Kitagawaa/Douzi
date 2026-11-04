import type { MockOrder, OrderInterrupt } from '../types/chat'

export function OrderPicker({ pending, busy, error, onSelect }: {
  pending: OrderInterrupt
  busy: boolean
  error: string
  onSelect: (order: MockOrder) => void
}) {
  return <div className="order-picker" aria-label="选择模拟订单" aria-busy={busy}>
    <p className="order-picker-hint">以下均为模拟订单，有效至 {new Date(pending.expires_at).toLocaleString('zh-CN')}</p>
    <div className="order-picker-list">
      {pending.orders.map((order) => <div className="order-picker-item" key={order.order_id}>
        <strong>{order.product_name}</strong>
        <dl className="citation-meta">
          <div><dt>订单号</dt><dd>{order.order_id}</dd></div>
          <div><dt>金额</dt><dd>¥{order.amount.toFixed(2)}</dd></div>
          <div><dt>状态</dt><dd>{order.status}</dd></div>
          <div><dt>签收日期</dt><dd>{order.signed_at || '未签收'}</dd></div>
        </dl>
        <button className="kb-button" type="button" disabled={busy} onClick={() => onSelect(order)}>{busy ? '处理中…' : '选择此订单'}</button>
      </div>)}
    </div>
    {error && <p className="kb-error" role="alert">{error}</p>}
  </div>
}
