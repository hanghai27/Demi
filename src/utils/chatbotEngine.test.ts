import test from 'node:test';
import assert from 'node:assert/strict';
import trafficSafetyData from '../data/trafficSafetyData.json' with {
  type: 'json',
};
import {
  FALLBACK_MESSAGE,
  findBotResponse,
  formatMessageTime,
  getNextStreamIndex,
  normalizeVietnamese,
} from './chatbotEngine.js';

const { qaData, suggestedQuestions } = trafficSafetyData;

function assertUniqueIds<T extends { id: string }>(items: readonly T[]) {
  assert.equal(new Set(items.map(({ id }) => id)).size, items.length);
}

test('normalizeVietnamese removes accents and normalizes whitespace', () => {
  assert.equal(
    normalizeVietnamese('  Mức   Phạt Đội Mũ Bảo Hiểm  '),
    'muc phat doi mu bao hiem'
  );
  assert.equal(normalizeVietnamese(null), '');
});

test('knowledge data has unique ids and complete entries', () => {
  assert.ok(suggestedQuestions.length > 0);
  assert.ok(qaData.length > 0);
  assertUniqueIds(suggestedQuestions);
  assertUniqueIds(qaData);
  assert.ok(
    suggestedQuestions.every(
      ({ id, topic, question }) => id.trim() && topic.trim() && question.trim()
    )
  );
  assert.ok(
    qaData.every(
      ({ id, keywords, answer }) =>
        id.trim() &&
        keywords.length > 0 &&
        keywords.every((keyword) => keyword.trim()) &&
        answer.trim()
    )
  );
});

test('greeting keyword returns the configured greeting', () => {
  const greeting = qaData.find(({ id }) => id === 'greeting');
  assert.ok(greeting);
  assert.equal(
    findBotResponse(greeting.keywords[0], qaData),
    greeting.answer
  );
});

test('suggested questions resolve to answers from the knowledge base', () => {
  for (const { question } of suggestedQuestions) {
    assert.notEqual(
      findBotResponse(question, qaData),
      FALLBACK_MESSAGE,
      `No answer found for "${question}"`
    );
  }
});

test('unknown and empty questions return the fallback message', () => {
  for (const question of ['giá vàng hôm nay bao nhiêu', '   ']) {
    assert.equal(findBotResponse(question, qaData), FALLBACK_MESSAGE);
  }
});

test('formatMessageTime pads hours and minutes and handles invalid dates', () => {
  assert.equal(
    formatMessageTime(new Date(2024, 10, 5, 9, 7)),
    '09:07'
  );
  assert.equal(formatMessageTime(new Date(Number.NaN)), '00:00');
});

test('getNextStreamIndex advances and clamps to the text length', () => {
  assert.equal(getNextStreamIndex(10, 0, 3), 3);
  assert.equal(getNextStreamIndex(10, 8, 3), 10);
  assert.equal(getNextStreamIndex(0, 0, 3), 0);
});
