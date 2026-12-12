// 사진 출처(어디서 온 사진인지) 목록과 해석 도움말을 모아 둔 코드
// 1. 첫 화면 검사 패널에서 이 목록을 '어디서 받은 사진인가요?' 버튼으로 보여줌 → 고른 id 가 기록(history)과 결과 화면에 같이 표시됨
// 2. hint 는 결과 카드 위에 한 줄로 보여주는 해석 도움말 → 같은 점수라도 출처에 따라 읽는 법이 다름을 알려줌
// 3. 분석 요청에는 보내지 않음 (api.ts 의 TODO 참고). 결과 화면 피드백을 보낼 때 route 로 같이 저장 (FeedbackCard)

export type SourceType = "camera" | "kakaotalk" | "sns" | "web" | "capture" | "unknown";

export interface SourceInfo {
  id: SourceType;
  label: string; // 2단계 버튼에 보이는 이름
  short: string; // 칩·기록 등 좁은 곳에 보이는 짧은 이름
  hint: string; // 결과 화면 해석 도움말
}

const RECOMPRESSED_HINT =
  "메신저·SNS·캡처를 거치면 재압축으로 점수가 '주의' 구간으로 내려갈 수 있고, EXIF 가 없는 것도 정상입니다";

export const SOURCES: SourceInfo[] = [
  {
    id: "camera",
    label: "직접 찍은 원본 (카메라·휴대폰)",
    short: "직접 촬영",
    hint: "원본 사진은 촬영 정보(EXIF)가 남아 있는 경우가 많아 점수를 가장 그대로 믿을 수 있습니다",
  },
  { id: "kakaotalk", label: "카카오톡으로 받은 사진", short: "카카오톡", hint: RECOMPRESSED_HINT },
  { id: "sns", label: "인스타그램·페이스북 등 SNS", short: "SNS", hint: RECOMPRESSED_HINT },
  {
    id: "web",
    label: "뉴스·커뮤니티·웹사이트 (크롬 등에서 저장)",
    short: "웹사이트",
    hint: "웹사이트에 올라간 이미지는 크기 조정·재압축을 거쳤을 수 있어 점수가 조금 낮게 나올 수 있습니다",
  },
  { id: "capture", label: "화면 캡처", short: "화면 캡처", hint: RECOMPRESSED_HINT },
  {
    id: "unknown",
    label: "잘 모르겠음",
    short: "출처 모름",
    hint: "출처를 모르면 재압축 여부를 알 수 없으니 '검증' 의 재압축 테스트로 같이 확인해 보세요",
  },
];

// id 로 출처 정보를 찾는 코드
// 1. 예전 기록처럼 값이 없거나 모르는 값이면 undefined → 화면에서 출처 표시를 생략함
export function findSource(id?: string | null): SourceInfo | undefined {
  return SOURCES.find((s) => s.id === id);
}

// 링크로 검사할 때의 출처 (사용자에게 묻지 않고 주소로 정함)
// 1. 링크면 "직접 촬영·카카오톡·화면 캡처" 는 해당하지 않음 → SNS 도메인이면 sns, 그 밖은 web
// 2. 주소를 읽지 못하면 web
const SNS_HOSTS = ["instagram.com", "facebook.com", "fb.com", "x.com", "twitter.com", "threads.net", "threads.com", "tiktok.com", "pinterest.com", "reddit.com", "band.us"];
export function sourceFromUrl(url: string): SourceType {
  try {
    const host = new URL(url).hostname.toLowerCase();
    return SNS_HOSTS.some((h) => host === h || host.endsWith(`.${h}`)) ? "sns" : "web";
  } catch {
    return "web";
  }
}
