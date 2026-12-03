import test from 'node:test';
import assert from 'node:assert/strict';
import demiKnowledgeData from '../data/demi-knowledge.json' with {
  type: 'json',
};
import {
  calculateCharacterSimilarity,
  calculateLevenshtein,
  calculateSimilarity,
  extractCharacterNgrams,
  extractKeywords,
  findBestAnswer,
  formatMessageTime,
  getNextStreamIndex,
  learnFromCommand,
  normalizeSearchText,
  normalizeText,
} from './chatbotEngine.js';

const { qaData, suggestedQuestions } = demiKnowledgeData;

function assertUniqueIds<T extends { id: string }>(items: readonly T[]) {
  assert.equal(new Set(items.map(({ id }) => id)).size, items.length);
}

test('normalizes Unicode canonically without removing language-specific marks', () => {
  assert.equal(normalizeText('  E\u0301COLE   中 文  '), 'école 中 文');
  assert.equal(normalizeText('العَرَبِيَّة'), 'العَرَبِيَّة');
  assert.equal(normalizeText(null), '');
  assert.equal(normalizeSearchText('  Câu hỏi ĐẶC BIỆT  '), 'cau hoi đac biet');
  assert.equal(normalizeSearchText('العَرَبِيَّة'), 'العَرَبِيَّة');
});

test('tokenizes every Unicode letter, including single-character alphabet items', () => {
  assert.deepEqual(extractKeywords('A B 中文 العربية é'), [
    'a', 'b', '中文', 'العربية', 'é',
  ]);
});

test('character n-grams and similarity are deterministic for multilingual text', () => {
  assert.deepEqual(extractCharacterNgrams('中文学习', 2), ['中文', '文学', '学习']);
  assert.equal(calculateCharacterSimilarity('hello world', 'hello world'), 1);
  assert.equal(calculateSimilarity('École', 'e\u0301cole'), 1);
  assert.ok(calculateSimilarity('explain an algorithm', 'explain the algorithm') > 0.3);
});

test('Levenshtein counts Unicode code points and handles empty strings', () => {
  assert.equal(calculateLevenshtein('🙂', ''), 1);
  assert.equal(calculateLevenshtein('café', 'cafe'), 1);
  assert.equal(calculateLevenshtein('', '中文'), 2);
});

test('bundled starter questions and records are generic and have unique IDs', () => {
  assert.ok(suggestedQuestions.length > 0);
  assert.ok(qaData.length > 0);
  assertUniqueIds(suggestedQuestions);
  assertUniqueIds(qaData);
  assert.ok(suggestedQuestions.every(({ id, topic, question }) =>
    id.trim() && topic.trim() && question.trim()
  ));
  assert.ok(suggestedQuestions.every(({ id, topic, question }) =>
    !['sug-capabilities', 'sug-translation', 'sug-privacy'].includes(id) &&
    !['Dịch thuật', 'Khả năng AI', 'Quyền riêng tư'].includes(topic) &&
    !/Demi có thể hỗ trợ những lĩnh vực nào\?|Dữ liệu trò chuyện của Demi được xử lý ở đâu\?/u.test(question)
  ));
  assert.ok(qaData.every(({ id, keywords, answer }) =>
    id.trim() && keywords.length > 0 && keywords.every((word) => word.trim()) && answer.trim()
  ));
  assert.equal(demiKnowledgeData.legalSources.length, 0);
});

test('exact knowledge lookup works across languages without source-specific rules', () => {
  const entry = {
    id: 'alphabet',
    question: 'What is the first letter?',
    keywords: ['first letter of the alphabet'],
    answer: 'A.',
  };
  assert.equal(findBestAnswer('WHAT is the first letter?', [entry]).answer, 'A.');
  assert.equal(findBestAnswer('Câu hỏi không có dữ kiện', []).status, 'unknown');
});

test('starter prompts offer general topics without pretending the static index answers all of them', () => {
  assert.ok(suggestedQuestions.some(({ id }) => id === 'sug-ideas'));
  assert.ok(suggestedQuestions.some(({ id }) => id === 'sug-research'));
  const alphabet = findBestAnswer('english alphabet', qaData);
  assert.equal(alphabet.status, 'matched');
  assert.match(alphabet.answer, /\b26\b/);
  assert.equal(findBestAnswer('unseen query with no evidence', qaData).status, 'unknown');
});

test('unapproved learned knowledge is not returned as a fact', () => {
  const result = findBestAnswer('What is a pending answer?', [{
    id: 'pending',
    question: 'What is a pending answer?',
    answer: 'Not approved.',
    status: 'pending',
  }]);
  assert.equal(result.status, 'unknown');
});

test('learning command creates a new record or an explicit duplicate review proposal', () => {
  const first = learnFromCommand('What is a token? | A unit of text.', []);
  assert.equal(first.ok, true);
  if (!first.ok) return;
  assert.equal(first.reviewRequired, false);

  const duplicate = learnFromCommand('What is a token? | Updated definition.', [first.entry]);
  assert.equal(duplicate.ok, true);
  if (!duplicate.ok) return;
  assert.equal(duplicate.reviewRequired, true);
  assert.equal(duplicate.duplicate.answer, 'A unit of text.');
  assert.equal(duplicate.entry.status, 'pending_review');
  assert.equal(duplicate.entry.answer, 'Updated definition.');
});

test('learning command validates syntax and bounded text', () => {
  assert.equal(learnFromCommand('question only', []).ok, false);
  assert.equal(learnFromCommand(' | answer', []).ok, false);
  assert.equal(learnFromCommand('question | ', []).ok, false);
});

test('time formatting and stream progress handle invalid and boundary values', () => {
  assert.equal(formatMessageTime(new Date(2024, 10, 5, 9, 7)), '09:07');
  assert.equal(formatMessageTime(new Date(Number.NaN)), '00:00');
  assert.equal(getNextStreamIndex(10, 0, 3), 3);
  assert.equal(getNextStreamIndex(10, 8, 3), 10);
  assert.equal(getNextStreamIndex(0, 0, 3), 0);
});
