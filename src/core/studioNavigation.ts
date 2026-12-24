/** View-only keyboard policy: dismissal is permitted for ordinary navigation
 * controls, never for an unknown/editing field, native select, open modal, or IME.
 */
export interface CompactEscapeContext {
 key:string; defaultPrevented:boolean; isComposing:boolean; modified:boolean; modalOpen:boolean;
 compactOpen:boolean; targetTag:string; contentEditable:boolean; insideOpenPane:boolean; ariaLabel:string|null;
}
const READONLY_NAV_INPUTS=new Set(['Selected expert or outer slice','Selected row','Selected column','Filter tensors']);
export function shouldDismissCompactPane(c:CompactEscapeContext):boolean{
 if(c.key!=='Escape'||c.defaultPrevented||c.isComposing||c.modified||c.modalOpen||!c.compactOpen)return false;
 if(c.contentEditable||c.targetTag==='SELECT'||c.targetTag==='TEXTAREA')return false;
 if(c.targetTag==='INPUT')return c.insideOpenPane&&c.ariaLabel!==null&&READONLY_NAV_INPUTS.has(c.ariaLabel);
 return true;
}
