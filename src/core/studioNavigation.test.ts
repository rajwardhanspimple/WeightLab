import {test} from 'node:test';
import assert from 'node:assert/strict';
import {shouldDismissCompactPane,type CompactEscapeContext} from './studioNavigation';
const context:CompactEscapeContext={key:'Escape',defaultPrevented:false,isComposing:false,modified:false,modalOpen:false,compactOpen:true,targetTag:'BUTTON',contentEditable:false,insideOpenPane:true,ariaLabel:null};
test('compact Escape permits only named existing selection/filter inputs and normal view controls',()=>{
 assert.equal(shouldDismissCompactPane(context),true);
 for(const ariaLabel of ['Selected expert or outer slice','Selected row','Selected column','Filter tensors'])assert.equal(shouldDismissCompactPane({...context,targetTag:'INPUT',ariaLabel}),true);
 assert.equal(shouldDismissCompactPane({...context,targetTag:'INPUT',ariaLabel:'Selected row',insideOpenPane:false}),false);
 for(const ariaLabel of ['Direct cell float value','Edit Scale','Bulk factor','Stream Hugging Face SafeTensors repository (explicit server opt-in)',null])assert.equal(shouldDismissCompactPane({...context,targetTag:'INPUT',ariaLabel}),false);
});
test('native selects, composing inputs, unknown textarea/contenteditable, modal and modified keys retain their own keyboard handling',()=>{
 for(const change of [{targetTag:'SELECT'},{targetTag:'TEXTAREA'},{contentEditable:true},{isComposing:true},{defaultPrevented:true},{modified:true},{modalOpen:true},{compactOpen:false},{key:'Enter'}])assert.equal(shouldDismissCompactPane({...context,...change}),false);
});
