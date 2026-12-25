import { Logo } from './Logo'

const TOPICS: { name: string; questions: string[] }[] = [
  {
    name: 'Protein',
    questions: ['How much protein do endurance athletes need per day?', 'What are complete and incomplete proteins?'],
  },
  {
    name: 'Hydration',
    questions: ['How much fluid should athletes drink during exercise?', 'What do electrolytes do during exercise?'],
  },
  {
    name: 'Vitamins & minerals',
    questions: ['Why is iron important and what foods have it?', 'What is the difference between fat- and water-soluble vitamins?'],
  },
  {
    name: 'Energy & meals',
    questions: ['What should I eat before a long training session?', 'How are carbohydrates stored in the body?'],
  },
]

export function EmptyState({ onAsk }: { onAsk: (q: string) => void }) {
  return (
    <section className="empty">
      <div className="empty-hero">
        <Logo size={56} />
        <h1>Ask a nutrition question.</h1>
        <p>
          Every answer comes from two open nutrition textbooks and cites the passages it used. If the
          textbooks don't cover it, the assistant says so instead of guessing.
        </p>
      </div>
      <div className="topics">
        {TOPICS.map((t) => (
          <div key={t.name} className="topic">
            <h2>{t.name}</h2>
            {t.questions.map((q) => (
              <button key={q} className="starter" onClick={() => onAsk(q)}>
                {q}
              </button>
            ))}
          </div>
        ))}
      </div>
    </section>
  )
}
