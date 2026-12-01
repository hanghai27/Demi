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
  extractKeywords,
  calculateLevenshtein,
  calculateSimilarity,
  learnFromCommand,
  findBestAnswer,
  areQuestionsCompatible,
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

test('extractKeywords keeps legal negatives and useful Vietnamese phrases', () => {
  const keys = extractKeywords('Xe máy không được vượt đèn đỏ khi chưa đủ tuổi');
  assert.ok(keys.includes('xe may'));
  assert.ok(keys.includes('vuot den do'));
  assert.ok(keys.includes('khong'));
  assert.ok(keys.includes('duoc'));
  assert.ok(keys.includes('chua'));
  assert.ok(extractKeywords('Giấy phép lái xe hạng A1 và B1').includes('a1'));
  assert.ok(extractKeywords('Giấy phép lái xe hạng A1 và B1').includes('b1'));
});
test('learning command creates and updates approved question records', () => {
  const first = learnFromCommand('Xe máy vượt đèn đỏ bị phạt bao nhiêu? | Trả lời thử', []);
  assert.equal(first.ok, true);
  assert.equal(first.entry.status, 'approved');
  const second = learnFromCommand('Xe máy vượt đèn đỏ bị phạt bao nhiêu? | Câu trả lời mới', [first.entry]);
  assert.equal(second.updated, true);
  assert.equal(second.entry.answer, 'Câu trả lời mới');
});
test('similarity and Levenshtein compare close Vietnamese questions', () => {
  assert.equal(calculateLevenshtein('xe may', 'xe may'), 0);
  assert.ok(calculateSimilarity('Cách tính mức phạt xe máy vượt đèn đỏ?', 'Mức phạt khi xe máy vượt đèn đỏ là bao nhiêu?') > 0.25);
});
test('matching refuses a motorcycle question against a car-only entry', () => {
  const result = findBestAnswer('Xe máy vượt đèn đỏ bị phạt bao nhiêu?', [{id:'car',keywords:['ô tô vượt đèn đỏ'],answer:'Mức phạt ô tô'}]);
  assert.equal(result.status, 'unknown');
});

test('known and learned questions return supported answers while unknowns stay unknown', () => {
 const known=findBestAnswer('Mức phạt xe máy vượt đèn đỏ?',qaData);
 assert.notEqual(known.status,'unknown');
 const learned={id:'learned',question:'Xe máy đi vào đường cấm bị phạt?',keywords:['xe máy','đường cấm'],answer:'Câu trả lời đã học'};
 assert.equal(findBestAnswer('Xe máy đi vào đường cấm bị phạt?', [learned]).answer,learned.answer);
 assert.equal(findBestAnswer('Giá vàng hôm nay?',qaData).status,'unknown');
});
test('legal discriminators include action, year and negation', () => {
 assert.equal(areQuestionsCompatible('Xe máy vượt đèn đỏ năm 2025','Ô tô vượt đèn đỏ năm 2025'),false);
 assert.equal(areQuestionsCompatible('Xe máy vượt đèn đỏ năm 2025','Xe máy vượt đèn đỏ năm 2026'),false);
 assert.equal(areQuestionsCompatible('Không được vượt đèn đỏ','Được vượt đèn đỏ'),false);
});
test('semantic paraphrase updates existing learned answer without duplicating', () => {
 const first=learnFromCommand('Cách tính mức phạt xe máy vượt đèn đỏ? | A',[]);
 const second=learnFromCommand('Mức phạt khi xe máy vượt đèn đỏ là bao nhiêu? | B',[first.entry]);
 assert.equal(second.updated,true);
 assert.equal(second.entry.id,first.entry.id);
 assert.equal(second.entry.answer,'B');
});


test('query scope cannot cross vehicle, action or year boundaries', () => {
  assert.equal(areQuestionsCompatible('Xe máy vượt đèn đỏ năm 2025', 'Ô tô vượt đèn đỏ năm 2025'), false);
  assert.equal(areQuestionsCompatible('Xe máy vượt đèn đỏ', 'Xe máy vi phạm nồng độ cồn'), false);
  assert.equal(areQuestionsCompatible('Xe máy vượt đèn đỏ năm 2026', 'Xe máy vượt đèn đỏ năm 2025'), false);
});

test('vehicle-specific penalty query without a vehicle asks for clarification', () => {
  const motorcycleOnly = {
    id: 'motorcycle-redlight',
    keywords: ['xe máy vượt đèn đỏ'],
    answer: 'Xe mô tô, xe gắn máy bị xử phạt theo quy định.',
  };
  const result = findBestAnswer('Mức phạt vượt đèn đỏ là bao nhiêu?', [motorcycleOnly]);
  assert.equal(result.status, 'ambiguous');
  assert.notEqual(result.answer, motorcycleOnly.answer);
});

test('specific truck scope is not misclassified as an ordinary car scope', () => {
  assert.equal(areQuestionsCompatible('Ô tô vi phạm vượt đèn đỏ', 'Xe tải vi phạm vượt đèn đỏ'), false);
  assert.equal(areQuestionsCompatible('Xe tải vi phạm vượt đèn đỏ', 'Ô tô tải vi phạm vượt đèn đỏ'), true);
});


test('Vietnamese question-final không is not treated as a legal negation', () => {
  assert.equal(areQuestionsCompatible('Có được phép vượt đèn đỏ không?', 'Vượt đèn đỏ'), true);
  assert.equal(areQuestionsCompatible('Không được vượt đèn đỏ', 'Được vượt đèn đỏ'), false);
  assert.equal(areQuestionsCompatible('Không đội mũ có bị phạt không?', 'Đội mũ bảo hiểm'), false);
});

test('current car child-safety question resolves from the updated 2026 dataset', () => {
  const exact = findBestAnswer('Trẻ em dưới 10 tuổi ô tô', qaData);
  assert.notEqual(exact.status, 'unknown');
  assert.match(exact.answer, /15\/08\/2026/);

  const naturalQuestion = findBestAnswer(
    'Ô tô chở trẻ dưới 10 tuổi có cần thiết bị an toàn không?',
    qaData,
  );
  assert.ok(['matched', 'ambiguous'].includes(naturalQuestion.status));
});

test('legal dataset contains corrected age, document and child passenger rules', () => {
  const underage = qaData.find((entry) => entry.id === 'underage');
  const documents = qaData.find((entry) => entry.id === 'documents');
  const childFront = qaData.find((entry) => entry.id === 'child-front-seat');
  const carChild = qaData.find((entry) => entry.id === 'car-child-safety');

  assert.ok(underage && documents && childFront && carChild);

  assert.match(underage.answer, /400\.000–600\.000 đồng/);
  assert.match(documents.answer, /Căn cước công dân không được liệt kê/);
  assert.match(childFront.answer, /Chỉ trẻ em dưới 06 tuổi thuộc ngoại lệ được chở ngồi phía trước/);
  assert.doesNotMatch(childFront.answer, /trẻ em dưới 06 tuổi ngồi phía trước bị phạt/);
  assert.match(carChild.answer, /15\/08\/2026/);
  assert.ok(trafficSafetyData.legalSources.some((source) => source.id === 'decree-238-2026'));
  const alcohol = qaData.find((entry) => entry.id === 'alcohol');
  const speeding = qaData.find((entry) => entry.id === 'speeding');
  const wrongWay = qaData.find((entry) => entry.id === 'wrong-way');
  const reckless = qaData.find((entry) => entry.id === 'reckless-driving');
  const hitAndRun = qaData.find((entry) => entry.id === 'hit-and-run');
  const highway = qaData.find((entry) => entry.id === 'highway-stopping');
  assert.ok(alcohol && speeding && wrongWay && reckless && hitAndRun && highway);
  assert.match(alcohol.answer, /xe mô tô, xe gắn máy: trên 50 đến 80.*trừ 06 điểm/is);
  assert.match(speeding.answer, /xe mô tô, xe gắn máy: vượt trên 20 km\/h.*trừ 04 điểm/i);
  assert.match(speeding.answer, /Không áp dụng hình thức tước GPLX 2–4 tháng/);
  assert.match(wrongWay.answer, /xe mô tô, xe gắn máy.*trừ 02 điểm/i);
  assert.match(reckless.answer, /tước GPLX 10–12 tháng và trừ 10 điểm/);
  assert.match(hitAndRun.answer, /phạt 8\.000\.000–10\.000\.000 đồng và trừ 06 điểm/i);
  assert.match(highway.answer, /đi vào đường cao tốc: phạt 4\.000\.000–6\.000\.000 đồng và trừ 06 điểm/);
});

test('prefers a narrow vehicle-specific record when a broader record has the same match score', () => {
  const broad = {
    id: 'all-vehicles',
    keywords: ['xe máy vượt đèn đỏ', 'ô tô vượt đèn đỏ'],
    answer: 'Câu trả lời tổng quát cho nhiều phương tiện.',
  };
  const motorcycle = {
    id: 'motorcycle-only',
    keywords: ['xe máy vượt đèn đỏ'],
    answer: 'Câu trả lời riêng cho xe máy.',
  };
  const result = findBestAnswer(
    'Mức phạt xe máy vượt đèn đỏ?',
    [broad, motorcycle],
  );
  assert.equal(result.entry.id, 'motorcycle-only');
  assert.equal(result.answer, motorcycle.answer);
});

test('does not use unapproved learned records as answers', () => {
  const result = findBestAnswer('Câu hỏi chưa duyệt?', [{
    id: 'pending',
    question: 'Câu hỏi chưa duyệt?',
    answer: 'Câu trả lời chưa duyệt.',
    status: 'pending',
  }]);
  assert.equal(result.status, 'unknown');
});


test('learn command accepts answers without a source and marks them as user-provided', () => {
  const result = learnFromCommand(
    'Câu hỏi không cần nguồn? | Câu trả lời do người dùng dạy.',
    []
  );
  assert.equal(result.ok, true);
  if (result.ok) {
    assert.equal(result.entry.source, 'user_learning');
    assert.equal(result.entry.status, 'approved');
    assert.equal(result.entry.answer, 'Câu trả lời do người dùng dạy.');
  }
});


test('exact short learned questions match even when all words are stopwords', () => {
  const learned = learnFromCommand('bạn là ai | tôi là Demi', []);
  assert.equal(learned.ok, true);
  if (!learned.ok) return;
  assert.deepEqual(extractKeywords(learned.entry.question), []);
  const result = findBestAnswer('bạn là ai', [learned.entry]);
  assert.equal(result.status, 'matched');
  assert.equal(result.answer, 'tôi là Demi');
  assert.equal(result.entry?.source, 'user_learning');
});

test('accent and punctuation variants still match exact short learned questions', () => {
  const learned = learnFromCommand('bạn là ai | tôi là Demi', []);
  assert.equal(learned.ok, true);
  if (!learned.ok) return;
  const result = findBestAnswer('BAN LA AI?', [learned.entry]);
  assert.equal(result.status, 'matched');
  assert.equal(result.answer, 'tôi là Demi');
});


test('learned stopword-only questions are answered by exact normalized match', () => {
  const learned = learnFromCommand('bạn là ai | Mình là Demi.', []);
  assert.equal(learned.ok, true);
  assert.deepEqual(learned.entry.keywords, []);

  const result = findBestAnswer('bạn là ai', [learned.entry]);
  assert.equal(result.status, 'matched');
  assert.equal(result.answer, 'Mình là Demi.');
  assert.equal(result.score, 1);
});
