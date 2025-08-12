# Annotation Instructions

## Person Values Annotation

This file describes the different kinship terminology for a specific language, and also defines the potential conflicts between terms when translated to English. 

The file is in a `json` format, with `values` holding a list of dictionaries, each representing a specific person-entity, which are themselves defined by:

- `original` : the specific name for the relationship in the target language
- `transliterated` : a transliterated version of `original` (for non-latin scripts, leave blank for latin scripts)
- `english_specific` : the specific translation of `original` into English -- this may not be a single word (and in cases of lexical gaps, no single word will exist so a phrase must be used)
- `english_general` : the general translation of `original` into English -- with this translation, a collision may occur that would not occur when using the `english_specific` translation above
- `special_attributes` : contains attributes which help us restrict slot filling. Each entity should have a `has_gender` attribute, with a value of either `masculine` or `feminine` (this is just used for matching names)
- `conflict` : a list of IDs which correspond to the other entities which conflict with this entity
- `id` : the unique id corresponding to this entity. starts at 0 and increments by 1 for each entity. The order doesn't have to correspond to the order in the JSON. 

In general, if two entities are different in their original but are the same in their `english_general` then they likely conflict. For example:
	- `ameh` is the Persian for `your father's sister` or `paternal aunt`. This is typically just translated to `aunt` in English. 
	- `khaleh` is the Persian for `your mother's sister` or `maternal aunt`. This is typically translated to `aunt` in English and represents a conflict with `ameh` above. 

The file is the one for Farsi as an example and starting point. You will likely have to add/remove/edit entities to match your language (e.g. your language may not differentiate between maternal/paternal uncle, in this case remove those entities)

## Basic Attributes Annotation on Google Sheets

To do the translations on the Google Sheet:

-  For `context_templates`, if the `template` in English is easily translated to the target language then it should not be changed, and the translation should be added under `translation`. If the sentence does not translate naturally to the target language, then feel free to modify the English to better match the translation. The templates contain slot values, denoted with `[]`. These values will always be denoted with English. These correspond to the types denoted by `value`.
- For `question_templates`, the same guidelines as above apply here. 
- For `values`:
	- We want these values to be natural for the target language so, for example names should be natural names found in the community of speakers, years and heights should match the systems of the community (e.g. Gregorian vs Solar calendar, metric vs imperial heights), and foods should be found commonly in the community, but doesn't necessarily have to be a specific cultural food. If a row has `Y` under `Modifiable` then you should change it to fit the language. 
	- Feel free to add as many values as you feel is relevant (minimum 3-4 maximum 7-8)
	- These values will be used to fill in the templates. For example: the `context_template` with template: `My [person]'s name is [has_name].` requires the `has_name` attibute, which has a value of `name`. This means that the `[has_name]` slot will be filled with values under `name`. **Make sure that the values you add make sense when used to fill the templates**. 

For some languages the templates will change depending on factors such as if the person is masculine or feminine. In this case, duplicate the row however times as is necessary, and mark the constraints for the template under `Constraints` (e.g. 'masculine'). As an example, German templates have two rows, one for masculine people and one for feminine people.

There is an accompanying file called `final_attributes_english_0.json` which is the format which the code uses. You don't have to modify this file, but it shows more explicilty how the slots will be filled and how constraints are denoted. 