export const FALLBACK_MESSAGE = 'Xin lỗi, mình chưa có thông tin về câu hỏi này. Bạn có muốn dạy mình không? Hãy gõ: /learn [câu hỏi] | [câu trả lời]';
export const MEDIUM_MATCH_MESSAGE = 'Mình tìm thấy một chủ đề gần giống, nhưng chưa đủ chắc chắn để trả lời chính xác. Bạn vui lòng diễn đạt rõ hơn loại phương tiện, hành vi và điều kiện áp dụng nhé.';
const STOPWORDS = new Set(['la','gi','bao','nhieu','the','nao','o','dau','khi','toi','ban','cho','hoi','v','v','va','hay','cua','co','mot','nhung','cac','thi','voi','ve','trong','nay','do','sao','hom']);
const NEGATIONS = ['khong','chua','duoc','khong duoc','chua duoc'];
const VEHICLES = ['xe may','mo to','xe gan may','xe dap dien','o to','oto','xe tai','xe khach','xe dap','nguoi di bo'];
const ACTIONS = ['vuot den do','den tin hieu','khong doi mu','doi mu','nong do con','su dung dien thoai','chay qua toc do','di nguoc chieu','cho qua so nguoi','dung do','gay tai nan'];
const CONDITIONS = ['gay tai nan','khong gay tai nan','co tai nan','khong co tai nan','duoi 18 tuoi','duoi 16 tuoi','duoi 50cc','tren 50cc'];
const YEAR_RE = /\b(20\d{2})\b/g;
export function normalizeVietnamese(text) {
  if (typeof text !== 'string') return '';
  return text.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g,'').replace(/đ/g,'d').replace(/[^\p{L}\p{N}\s]/gu,' ').replace(/\s+/g,' ').trim();
}
export function extractKeywords(text) {
  const value=normalizeVietnamese(text); if(!value)return [];
  const phrases=['giay phep lai xe','nong do con','den do','xe may','o to','mu bao hiem','vuot den do','tin hieu den','chua du tuoi','khong doi mu','khong duoc','chua duoc'];
  const out=phrases.filter(p=>value.includes(p));
  for(const token of value.split(' ')) if((token.length>2||/^\d+(cc|cm3|mg|ml|kmh)$/.test(token))&&!STOPWORDS.has(token))out.push(token);
  return [...new Set(out)];
}
export function calculateLevenshtein(a,b) {
  const x=normalizeVietnamese(a),y=normalizeVietnamese(b); if(!x)return y.length;if(!y)return x.length;
  let prev=Array.from({length:y.length+1},(_,i)=>i);
  for(let i=1;i<=x.length;i++){const row=[i];for(let j=1;j<=y.length;j++)row[j]=Math.min(row[j-1]+1,prev[j]+1,prev[j-1]+(x[i-1]===y[j-1]?0:1));prev=row;}
  return prev[y.length];
}
export function calculateSimilarity(a,b) {
  const x=normalizeVietnamese(a),y=normalizeVietnamese(b);if(!x||!y)return 0;
  const edit=1-calculateLevenshtein(x,y)/Math.max(x.length,y.length);
  const ax=new Set(extractKeywords(x)),by=new Set(extractKeywords(y));
  const overlap=[...ax].filter(k=>by.has(k)).length/Math.max(1,new Set([...ax,...by]).size);
  return Math.max(0,Math.min(1,edit*.45+overlap*.55));
}
function dimensions(text) {
  const v=normalizeVietnamese(text);
  return {vehicles:VEHICLES.filter(x=>v.includes(x)),actions:ACTIONS.filter(x=>v.includes(x)),conditions:CONDITIONS.filter(x=>v.includes(x)),years:[...v.matchAll(YEAR_RE)].map(x=>x[1]),negations:NEGATIONS.filter(x=>new RegExp('(^| )'+x+'( |$)').test(v))};
}
export function areQuestionsCompatible(a,b) {
  const x=dimensions(a),y=dimensions(b);
  for(const key of ['vehicles','actions','years','conditions'])if(x[key].length&&y[key].length&&(x[key].length!==y[key].length||!x[key].every(v=>y[key].includes(v))))return false;
  if(x.negations.join('|')!==y.negations.join('|')&&(x.negations.length||y.negations.length))return false;
  return true;
}
export function findBestAnswer(question,entries=[],options={}) {
  if(typeof question!=='string'||!question.trim()||!Array.isArray(entries))return {status:'unknown',answer:FALLBACK_MESSAGE,question};
  let best=null,score=0;
  for(const item of entries){if(!item||typeof item.answer!=='string'||!item.answer.trim())continue;
    const candidates=[item.question,...(Array.isArray(item.keywords)?item.keywords:[])].filter(Boolean).filter(c=>areQuestionsCompatible(question,c));if(!candidates.length)continue;
    const normalizedQuestion=normalizeVietnamese(question);
    let s=0;for(const c of candidates){const normalizedCandidate=normalizeVietnamese(c);s=Math.max(s,calculateSimilarity(question,c),normalizedQuestion===normalizedCandidate?1:0);}
    const keys=extractKeywords(question),known=(item.keywords||[]).flatMap(extractKeywords),overlap=keys.filter(k=>known.includes(k)).length/Math.max(1,keys.length);
    const matchingKeys=keys.filter(key=>known.includes(key));
    if(keys.length&&matchingKeys.length<Math.min(2,keys.length))continue;
    s=Math.max(s,s*.72+overlap*.28);if(s>score){score=s;best=item;}
  }
  if(best&&score>=(options.highThreshold??.52))return {status:'matched',answer:best.answer,entry:best,score,question};
  if(best&&score>=(options.mediumThreshold??.34))return {status:'ambiguous',answer:MEDIUM_MATCH_MESSAGE,entry:best,score,question};
  return {status:'unknown',answer:FALLBACK_MESSAGE,question};
}
export function findBotResponse(input,entries=[]) { return findBestAnswer(input,entries).answer; }
export function learnFromCommand(payload,existing=[]) {
  const raw=String(payload??''),i=raw.indexOf('|');if(i<1)return {ok:false,error:'Cú pháp: /learn [câu hỏi] | [câu trả lời]'};
  const question=raw.slice(0,i).trim(),answer=raw.slice(i+1).trim(),valid=validateLearnedKnowledge({question,answer});if(!valid.valid)return {ok:false,error:valid.error};
  const duplicate=existing.find(x=>x.question&&areQuestionsCompatible(question,x.question)&&calculateSimilarity(question,x.question)>=0.55),now=new Date().toISOString();
  const entry=duplicate?{...duplicate,question,answer,keywords:extractKeywords(question),status:'approved',updatedAt:now}:{id:'learn_'+Date.now().toString(36)+'_'+Math.random().toString(36).slice(2,9),question,answer,keywords:extractKeywords(question),status:'approved',source:'user_learning',createdAt:now,updatedAt:now};
  return {ok:true,updated:Boolean(duplicate),entry};
}
export function validateLearnedKnowledge(entry) {
  if(!entry||typeof entry.question!=='string'||!entry.question.trim())return {valid:false,error:'Câu hỏi không được để trống.'};
  if(entry.question.trim().length>500)return {valid:false,error:'Câu hỏi tối đa 500 ký tự.'};
  if(typeof entry.answer!=='string'||!entry.answer.trim())return {valid:false,error:'Câu trả lời không được để trống.'};
  if(entry.answer.trim().length>10000)return {valid:false,error:'Câu trả lời tối đa 10.000 ký tự.'};
  return {valid:true};
}
export function formatMessageTime(date=new Date()) {
  const d=date instanceof Date?date:new Date(date);if(Number.isNaN(d.getTime()))return '00:00';
  return String(d.getHours()).padStart(2,'0')+':'+String(d.getMinutes()).padStart(2,'0');
}
export function getNextStreamIndex(total,current,step=3) {if(typeof total!=='number'||total<=0)return 0;return Math.min(total,Math.max(0,current||0)+Math.max(1,step||1));}
