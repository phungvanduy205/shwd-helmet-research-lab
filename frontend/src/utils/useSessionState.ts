import { useEffect, useState } from 'react';

// Keep navigation and filters scoped to this browser tab.
export function useSessionState<T extends string | number>(key: string, initial: T, choices?: readonly T[]) {
  const storageKey = 'shwd:' + key;
  const [value, setValue] = useState<T>(() => {
    try {
      const saved = JSON.parse(sessionStorage.getItem(storageKey) ?? 'null');
      if (typeof saved !== typeof initial || (choices && !choices.includes(saved))) return initial;
      if (typeof saved === 'number' && (!Number.isSafeInteger(saved) || saved < 1)) return initial;
      return saved;
    } catch {
      return initial;
    }
  });
  useEffect(() => {
    try {
      sessionStorage.setItem(storageKey, JSON.stringify(value));
    } catch {
      // Storage may be blocked by browser privacy settings.
    }
  }, [storageKey, value]);
  return [value, setValue] as const;
}
