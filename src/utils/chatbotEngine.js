export const FALLBACK_MESSAGE =
  'Mình chưa tìm thấy thông tin phù hợp trong kho dữ liệu hiện có. Hãy nêu rõ loại phương tiện và tình huống; gõ /help để xem lệnh hỗ trợ. Với quy định pháp luật, vui lòng đối chiếu văn bản chính thức.';

/**
 * Chuẩn hóa chuỗi tiếng Việt (chuyển chữ thường, loại bỏ dấu phụ) để hỗ trợ so khớp từ khóa linh hoạt.
 */
export function normalizeVietnamese(text) {
  if (typeof text !== 'string') {
    return '';
  }

  return text
    .toLowerCase()
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '')
    .replace(/đ/g, 'd')
    .replace(/\s+/g, ' ')
    .trim();
}

/**
 * Tìm câu trả lời phù hợp nhất từ qaData bằng .includes() và điểm so khớp từ khóa.
 */
export function findBotResponse(userInput, entries = []) {
  if (typeof userInput !== 'string' || !userInput.trim()) {
    return FALLBACK_MESSAGE;
  }
  if (!Array.isArray(entries)) {
    return FALLBACK_MESSAGE;
  }

  const lowerInput = userInput.toLowerCase().trim();
  const normalizedInput = normalizeVietnamese(userInput);

  let bestMatch = null;
  let bestScore = 0;

  for (const item of entries) {
    if (!item || !Array.isArray(item.keywords)) {
      continue;
    }

    let score = 0;
    for (const keyword of item.keywords) {
      const lowerKeyword = keyword.toLowerCase();
      const normalizedKeyword = normalizeVietnamese(keyword);

      if (normalizedKeyword.length <= 3) {
        const escaped = normalizedKeyword.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
        const wordRegex = new RegExp(`(^|\\s)${escaped}(\\s|[?!.,]|$)`);
        if (wordRegex.test(normalizedInput)) {
          score += normalizedKeyword.length + 5;
        }
        continue;
      }

      if (lowerInput.includes(lowerKeyword)) {
        // Ưu tiên từ khóa khớp chính xác dấu và dài hơn
        score += lowerKeyword.length + 10;
      } else if (
        normalizedKeyword.length > 0 &&
        normalizedInput.includes(normalizedKeyword)
      ) {
        score += normalizedKeyword.length;
      }
    }

    if (score > bestScore) {
      bestScore = score;
      bestMatch = item;
    }
  }

  return bestMatch ? bestMatch.answer : FALLBACK_MESSAGE;
}

/**
 * Định dạng thời gian hiển thị trên bong bóng tin nhắn (HH:mm).
 */
export function formatMessageTime(date = new Date()) {
  const validDate = date instanceof Date ? date : new Date(date);
  if (Number.isNaN(validDate.getTime())) {
    return '00:00';
  }

  const hours = String(validDate.getHours()).padStart(2, '0');
  const minutes = String(validDate.getMinutes()).padStart(2, '0');
  return `${hours}:${minutes}`;
}

/**
 * Tính vị trí ký tự tiếp theo cho hiệu ứng đánh chữ (typing effect) của bot.
 */
export function getNextStreamIndex(totalLength, currentIndex, step = 3) {
  if (typeof totalLength !== 'number' || totalLength <= 0) {
    return 0;
  }
  const safeCurrent = Math.max(0, currentIndex || 0);
  const safeStep = Math.max(1, step || 1);
  return Math.min(totalLength, safeCurrent + safeStep);
}

