import { clsx, type ClassValue } from "clsx"
import { twMerge } from "tailwind-merge"

/**
 * Combine conditional class values and resolve conflicting Tailwind utilities.
 *
 * @param inputs - Strings, arrays, or conditional objects accepted by clsx.
 * @returns One class string; tailwind-merge resolves conflicting utility groups.
 */
export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

const EMPTY_FIELD_MARKERS = new Set<unknown>([false, null, undefined, "", " ", "[]", "{}"]);

/**
 * Recognize values treated as empty by dictionary/UI utilities.
 *
 * @param value - Arbitrary value to inspect without modifying it.
 * @returns True for normal JavaScript falsy values, empty arrays/objects, and the
 * explicit strings " ", "[]", and "{}". This is not a general trim operation:
 * for example, two spaces are not the same special value as one space.
 */
export function isEmptyFieldValue(value: unknown): boolean {
    if (EMPTY_FIELD_MARKERS.has(value)) return true;
    if (Array.isArray(value)) return value.length === 0;
    if (typeof value === "object" && value !== null) return Object.keys(value).length === 0;
    return !value;
}

/**
 * Assign one object property while keeping its key/value types related.
 *
 * @param targetObject - Object to modify in place.
 * @param key - Property whose value type is selected by the generic key K.
 * @param value - Value valid for that specific property, rather than any property of O.
 * The return value is void; the original object receives the assignment.
 */
export function setFieldValue<O extends object, K extends keyof O>(targetObject: O, key: K, value: O[K]) {
    targetObject[key] = value;
}

